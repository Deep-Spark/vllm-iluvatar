# SPDX-License-Identifier: Apache-2.0
"""IxInfer TN/NN v2 experts, independently composed from operator primitives."""

import ixformer.inference.functions as ops
import torch
from ixformer.inference.backend_registry import registry
from vllm.forward_context import get_forward_context

from vllm_iluvatar import envs
from vllm_iluvatar.model_executor.layers.fused_moe.ilu_decode_metadata import (
    _ensure_cuda_graph_safe_dispatch,
    _is_only_decode,
    _metadata_free_graph_capture,
)
from vllm_iluvatar.model_executor.layers.fused_moe.ilu_int8_packed_prefill_dispatch import (
    DECODE_INDEX_MAX_TOKENS,
    PACKED_INT8_DECODE_MAX_TOKENS,
    expand_packed_routed_rows,
)

from .ilu_compute_backend import (
    MoEComputeBackend,
    MoEWeights,
    MoEWeightSpec,
    MoEWorkspaceSpec,
    register_moe_backend,
)
from .ilu_ixmm_w4a8 import (
    _prepare_ixmm_nn_weights,
    _run_ixmm_fc1_act_quant,
    _w4a8_nn_grouped_support_error,
    eager_v4_fc1,
    get_v4_weight_scale,
    is_v4_weight,
    v4_fc1,
    v4_to_nn,
)

# SwiGLU-OAI, in the two layouts a checkpoint can declare. The activation op is
# interleaved-only, so the packed-halves variant is converted before the call.
_SWIGLUSTEP = "swiglustep"
_SWIGLUSTEP_LIMIT = 7.0
_SWIGLUOAI = "swigluoai"
_SWIGLUOAI_UNINTERLEAVE = "swigluoai_uninterleave"
_SWIGLUOAI_ACTIVATIONS = (_SWIGLUOAI, _SWIGLUOAI_UNINTERLEAVE)

# ``activation_swigluoai_dynamic_scaled_int8`` takes no coefficients: it applies
# ``ref_swigluoai_and_mul``, which clamps at 7.0, scales the swish gate by 1.702
# and adds 1.0 to the up branch. A checkpoint asking for anything else has to be
# rejected rather than silently run as this activation.
_SWIGLUOAI_LIMIT, _SWIGLUOAI_ALPHA, _SWIGLUOAI_BETA = 7.0, 1.702, 1.0

# Interleaved GEMM1 output, held only for SwiGLU-OAI.
_INTERLEAVED = "gemm1_interleaved"


@register_moe_backend
class IxInferW4A8Backend(MoEComputeBackend):
    name = "ixinfer_w4a8"
    pack_version = 2
    requires_activation_limit = False
    priority = 20
    supported_layouts = {"ivcore11": ("NN", "TN"), "ivcore30": ("TN",)}
    supported_batched_activations = ("silu", "swiglu", *_SWIGLUOAI_ACTIVATIONS)
    supported_activations = ("silu", "swiglu", _SWIGLUSTEP, *_SWIGLUOAI_ACTIVATIONS)
    default_group_size = -1
    weight_specs = {
        (layout, -1): MoEWeightSpec(
            f"ixinfer_w4a8_{layout.lower()}_v2", layout, torch.int8, code_multiplier=18
        )
        for layout in ("TN", "NN")
    }

    # ``moe_w4a8_group_gemm`` / ``moe_w4a8_group_gemv`` shape rules per weight
    # layout for per-channel (``group_size=-1``) W4A8, as ``(N multiple, K multiple)``.
    # With ``group_size=-1``, libcuinfer drops to STAGE=1 when ``K < 256``, so
    # the real kernel lower bound is ``K >= BLOCK_SIZE_K`` (64 for NN, 128 for TN)
    # -- the same bounds ``W4A8GroupGemmInfo(..., group_size=-1)`` pads to.
    _SHAPE_RULES = {"NN": (128, 64), "TN": (16, 128)}
    _MIN_K = {"NN": 64, "TN": 128}

    def __init__(self, config, selection):
        super().__init__(config, selection)
        # Freeze NN GEMV policy per instance before graph capture. TN keeps
        # IxFormer facade selection, as in the existing W4A8 implementation.
        self._nn_perf = envs.VLLM_ILU_MOE_W4A8_GEMV_PERF
        self._gemv_backends = (
            frozenset(
                registry.available_backends("moe_w4a8_group_gemv", selection.arch)
            )
            if selection.layout == "NN"
            else frozenset()
        )
        self._ixmm_decode_available = False
        if (
            selection.arch == "ivcore11"
            and selection.layout == "NN"
            and self.weight_spec.scale_group_size == -1
            and self.pack_version in (1, 2)
        ):
            try:
                from ixformer.inference.ixmm_backend import ixmm_available

                self._ixmm_decode_available = ixmm_available() and (
                    "ixmm"
                    in registry.available_backends(
                        "moe_w4a8_group_gemm_ixmm", selection.arch
                    )
                )
            except (ImportError, AttributeError):
                self._ixmm_decode_available = False

    @property
    def supports_packed_int8_prefill(self) -> bool:
        """Accept packed Prefill on supported W4A8 projections."""
        return (
            self.selection.arch == "ivcore11"
            and self.selection.layout in ("NN", "TN")
            and self.config.w13_k == self.hidden
            # TN GEMM needs at least two local experts on this rank.
            and (self.selection.layout == "NN" or self.local_num_experts >= 2)
        )

    @property
    def supports_ixmm_decode(self) -> bool:
        """Whether NN v1/v2 EP decode on ivcore11 can run the IXMM packed path."""
        return (
            self.selection.arch == "ivcore11"
            and self.selection.layout == "NN"
            and self.weight_spec.scale_group_size == -1
            and self.pack_version in (1, 2)
            and self._ixmm_decode_available
            and not self._nn_perf
            and envs.VLLM_ILU_MOE_EP_LL_MOE_ALGO != "FUSED"
            and self.config.activation in ("silu", "swiglu")
            and self.config.w13_k == self.hidden
            and self.config.w2_k == self.intermediate
            and self.config.w2_n == self.hidden
        )

    @property
    def supports_packed_int8_decode(self) -> bool:
        """Accept packed INT8 decode packets via the IXMM NN EP decode path."""
        return self.supports_ixmm_decode

    @property
    def supports_prequantized_int8(self) -> bool:
        """Accept prequantized/packed INT8 inputs for both Prefill (format=0) and Decode GEMV (format=1)."""
        return (
            self.selection.arch == "ivcore11"
            and self.selection.layout in ("NN", "TN")
            and self.pack_version == 2
            and self.config.w13_k == self.hidden
            and self.hidden % 128 == 0
            and (self.selection.layout == "NN" or self.local_num_experts >= 2)
        )

    # [ILU override] MoEComputeBackend.dimension_error -- delta: the rule the
    # W4A8 kernels actually enforce, instead of the weight spec's single 256.
    # That scalar is a proxy: it is sufficient but not necessary, and it turns
    # away shapes the kernels run, e.g. MiniMax-M3 at TP8, whose intermediate
    # is 384 per rank. N and K differ per projection, so each is checked.
    @classmethod
    def dimension_error(cls, config, layout):
        if config.w2_k < config.intermediate:
            return f"{cls.name} w2 K is smaller than the logical intermediate width"
        if min(config.w13_k, config.w2_n) < config.hidden:
            return (
                f"{cls.name} runtime hidden dimensions are smaller than logical hidden"
            )
        n_multiple, k_multiple = cls._SHAPE_RULES[layout]
        min_k = cls._MIN_K[layout]
        for projection, n, k in (
            ("w13", 2 * config.intermediate, config.w13_k),
            ("w2", config.w2_n, config.w2_k),
        ):
            if n % n_multiple or k % k_multiple or k < min_k:
                return (
                    f"{cls.name} {layout} requires {projection} N % "
                    f"{n_multiple} == 0 and K % {k_multiple} == 0 with K >= "
                    f"{min_k}; got N={n}, K={k}"
                )
        return None

    # [ILU override] MoEComputeBackend.support_error -- delta: SwiGLU-OAI
    # coefficients are baked into the activation op, so they are part of what
    # this backend can and cannot consume.
    @classmethod
    def support_error(cls, config, selection):
        error = super().support_error(config, selection)
        if error is not None:
            return error
        if config.activation == _SWIGLUSTEP and config.limit not in (
            None,
            _SWIGLUSTEP_LIMIT,
        ):
            return f"{cls.name} supports SwiGLUStep with limit 7, got {config.limit}"
        if config.activation not in _SWIGLUOAI_ACTIVATIONS:
            return None
        for name, value, baked in (
            ("limit", config.limit, _SWIGLUOAI_LIMIT),
            ("alpha", config.alpha, _SWIGLUOAI_ALPHA),
            ("beta", config.beta, _SWIGLUOAI_BETA),
        ):
            # None means the layer left it at the activation's own default,
            # which is the baked value.
            if value is not None and float(value) != baked:
                return (
                    f"{cls.name} runs SwiGLU-OAI through an op with {name}="
                    f"{baked} compiled in; this layer asks for {value}"
                )
        return None

    # [ILU override] MoEComputeBackend.workspace_spec -- delta: SwiGLU-OAI needs
    # a second [rows, 2I] buffer, because its op reads interleaved gate/up pairs
    # while the grouped GEMM writes packed halves.
    def workspace_spec(self, rows, dtype, *, batched=False, skip_sort=False):
        spec = super().workspace_spec(rows, dtype, batched=batched, skip_sort=skip_sort)
        if self.config.activation not in _SWIGLUOAI_ACTIVATIONS:
            return spec
        return MoEWorkspaceSpec(
            {
                **spec.buffers,
                _INTERLEAVED: ((rows, 2 * self.intermediate), dtype),
            }
        )

    def _activation_quant(self, intermediate, order, decode, workspace):
        """GEMM1 output -> activation -> per-row INT8 for GEMM2."""
        quant_args = dict(
            output_format=int(decode and self.pack_version == 2),
            dst_to_src=order,
            check_valid=bool(decode and order is not None),
        )
        if self.config.w2_k != self.intermediate:
            quant_args["output_padding"] = self.config.w2_k - self.intermediate
        if self.config.activation == _SWIGLUSTEP:
            return ops.activation_dynamic_scaled_int8(
                input=intermediate,
                act_type=_SWIGLUSTEP,
                **quant_args,
            )
        if self.config.activation not in _SWIGLUOAI_ACTIVATIONS:
            if self.limit is None:
                # Match the offline W4A8 plain-SwiGLU path (FP32 intermediate
                # before INT8 quant, avoiding swiglu_limit's BF16 rounding).
                return ops.activation_dynamic_scaled_int8(
                    input=intermediate,
                    act_type="swiglu",
                    **quant_args,
                )
            return ops.swiglu_limit_dynamic_scaled_int8(
                input=intermediate,
                limit=float(self.limit),
                **quant_args,
            )
        if self.config.activation == _SWIGLUOAI_UNINTERLEAVE:
            rows, columns = intermediate.shape
            interleaved = workspace.get(_INTERLEAVED, rows)
            half = columns // 2
            interleaved[:, 0::2].copy_(intermediate[:, :half])
            interleaved[:, 1::2].copy_(intermediate[:, half:])
            intermediate = interleaved
        return ops.activation_swigluoai_dynamic_scaled_int8(
            input=intermediate,
            **quant_args,
        )

    def _gemv(self, **args):
        backend = None
        if self.selection.layout == "NN":
            if (
                self._nn_perf
                and "ixformer_perf" in self._gemv_backends
                and ops.moe_w4a8_group_gemv_perf_supported(**args)
            ):
                backend = "ixformer_perf"
            elif "ixinfer" in self._gemv_backends:
                backend = "ixinfer"
            else:
                raise RuntimeError("No available W4A8 NN GEMV implementation")
        return ops.moe_w4a8_group_gemv(**args, backend=backend)

    def gemm(
        self,
        weights,
        x,
        scale,
        prefix,
        counts,
        dtype,
        *,
        decode=False,
        order=None,
        dense=None,
        output=None,
    ):
        weight = getattr(weights, prefix + "_weight")
        if prefix == "w13" and is_v4_weight(weight):
            weight = v4_to_nn(weight)
        args = dict(
            input=x,
            i_scales=scale,
            weight=weight,
            w_scales=getattr(weights, prefix + "_weight_scale"),
            output_dtype=dtype,
            tokens_per_experts=counts,
            dst_to_src=order,
            format=0 if self.selection.layout == "NN" else 2,
            group_size=self.weight_spec.scale_group_size,
            output=output,
        )
        if decode and self.pack_version == 1:
            if dtype != torch.bfloat16:
                raise ValueError("IxInfer NN/v1 Graph GEMM requires BF16 output")
            if output is None:
                output = torch.empty(
                    (x.shape[0], args["w_scales"].shape[-1]),
                    device=x.device,
                    dtype=dtype,
                )
            args.update(i_scales=scale.reshape(-1).contiguous(), output=output)
            ops.moe_w4a8_group_gemm(**args, version=1, enable_cuda_graph=True)
            return output
        if decode:
            return self._gemv(**args, dense_tokens_per_experts=dense)
        return ops.moe_w4a8_group_gemm(**args, version=self.pack_version)

    def _run_ep_packed_ixmm_decode(
        self,
        x,
        weights,
        topk_weights,
        topk_ids,
        expert_map,
        *,
        workspace,
        output=None,
        residual=None,
        quantized_input=None,
    ):
        """EP decode on ivcore11 NN v1/v2 via IXMM grouped GEMM (alpha=code_multiplier)."""
        full = topk_ids.numel()
        start, end = self.local_range(expert_map)
        layout = workspace.get("layout")
        inverse = workspace.get("mapping")
        sorted_ids = torch.empty(full, dtype=torch.int32, device=x.device)
        index_op = (
            ops.moe_compute_token_index_ep_packed_for_decode
            if x.shape[0] <= DECODE_INDEX_MAX_TOKENS
            else ops.moe_compute_token_index_ep_packed
        )
        src, _, routing_weights, offsets, _, total = index_op(
            topk_ids=topk_ids.to(torch.int32),
            num_experts=self.global_num_experts,
            start_expert_id=start,
            end_expert_id=end,
            topk_weights=topk_weights,
            dst_to_src=sorted_ids,
            graph_safe=True,
            group_layout=layout,
            packed_to_expert_row=inverse,
        )
        if quantized_input is not None:
            source, source_scale = quantized_input
            if type(source_scale) is int:
                act, scales = expand_packed_routed_rows(
                    source, source_scale, src, full, topk_ids.shape[-1]
                )
            else:
                act = source.new_empty((full, self.hidden), dtype=torch.int8)
                scales = source.new_empty(full, dtype=torch.float32)
                ops.moe_expand_input_ep(
                    hidden_states=source,
                    src_to_expert_row=src,
                    expand_tokens=full,
                    topk=topk_ids.shape[-1],
                    output=act,
                    input_scale=source_scale.reshape(-1),
                    output_scale=scales,
                    output_format=0,
                )
        else:
            act, scales = ops.moe_expand_input_dynamic_scaled_int8(
                hidden_states=x,
                dst_to_src=sorted_ids,
                dst_tokens=full,
                topk=topk_ids.shape[-1],
                src_to_dst=src,
                output_format=0,
                check_valid=True,
            )
        ixmm_alpha = float(self.weight_spec.code_multiplier)
        intermediate = workspace.get("gemm1")
        if is_v4_weight(weights.w13_weight):
            v4_fc1(
                act,
                weights.w13_weight,
                scales.reshape(-1).contiguous(),
                get_v4_weight_scale(weights.w13_weight),
                layout,
                intermediate,
            )
        else:
            ops.moe_w4a8_group_gemm_ixmm(
                act,
                weights.w13_weight,
                scales.reshape(-1).contiguous(),
                weights.w13_weight_scale.reshape(self.local_num_experts, -1),
                layout,
                output=intermediate,
                group_size=0,
                alpha=ixmm_alpha,
                backend="ixmm",
            )
        del act, scales
        workspace.release("input", "input_scale")
        act, scales = ops.activation_dynamic_scaled_int8(
            input=intermediate,
            act_type="swiglu",
            output_format=0,
            expand_tokens_gpu=total,
            limit=self.limit,
        )
        del intermediate
        workspace.release("gemm1")
        out = workspace.get("gemm2")
        ops.moe_w4a8_group_gemm_ixmm(
            act,
            weights.w2_weight,
            scales.reshape(-1).contiguous(),
            weights.w2_weight_scale.reshape(self.local_num_experts, -1),
            layout,
            output=out,
            group_size=0,
            alpha=ixmm_alpha,
            backend="ixmm",
        )
        del act, scales
        return ops.moe_output_reduce_sum_ep(
            input=out,
            token_row_offsets=offsets,
            weights=routing_weights,
            scaling_factor=self.output_scale,
            output=output,
            extra_residual=residual,
            packed_to_expert_row=inverse,
        )

    def run_standard(
        self,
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
        if quantized_input is not None:
            if not (
                self.supports_packed_int8_prefill
                or self.supports_packed_int8_decode
                or self.supports_prequantized_int8
            ):
                raise ValueError(
                    f"{self.__class__.__name__} ({self.selection.arch}/"
                    f"{self.selection.layout}/v{self.pack_version}) does not "
                    "support packed INT8 prefill or decode inputs"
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
                    source_scale != self.hidden
                    or source.shape[1] < self.hidden + 4
                    or source.shape[1] % 16 != 0
                ):
                    raise ValueError("Invalid packed INT8 quantized_input")
            elif (
                not self.supports_prequantized_int8
                or source.shape[1] != self.hidden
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
                or output.shape != (source.shape[0], self.hidden)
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

        if x.shape[0] == 0:
            return self.empty_standard_output(x, output, residual)
        ctx = get_forward_context()
        metadata = getattr(ctx, "dp_metadata", None)
        decode = _is_only_decode(ctx.attn_metadata) or _metadata_free_graph_capture(
            ctx.attn_metadata, ctx
        )
        is_capturing = (
            torch.cuda.is_available() and torch.cuda.is_current_stream_capturing()
        )
        if metadata is not None and not is_capturing:
            decode = bool(metadata.all_ranks_decode_only)
        _ensure_cuda_graph_safe_dispatch(decode, ctx.attn_metadata)
        is_packed_q = quantized_input is not None and type(quantized_input[1]) is int
        ixmm_max_tokens = (
            PACKED_INT8_DECODE_MAX_TOKENS if is_packed_q else DECODE_INDEX_MAX_TOKENS
        )
        use_ixmm_decode = (
            decode
            and self.supports_ixmm_decode
            and expert_map is not None
            and 0 < x.shape[0] <= ixmm_max_tokens
            and output_dtype == torch.bfloat16
        )
        if decode and quantized_input is not None:
            if is_packed_q:
                if not (
                    use_ixmm_decode
                    or (self.supports_prequantized_int8 and expert_map is not None)
                ):
                    raise ValueError(
                        "Packed INT8 routed rows require eager Prefill/Mixed or "
                        "supported EP Decode"
                    )
            elif not self.supports_prequantized_int8:
                raise ValueError(
                    "Prequantized INT8 decode requires ivcore11 W4A8 v2 with "
                    "128-aligned hidden size"
                )
        if use_ixmm_decode:
            return self._run_ep_packed_ixmm_decode(
                x,
                weights,
                topk_weights,
                topk_ids,
                expert_map,
                workspace=workspace,
                output=output,
                residual=residual,
                quantized_input=quantized_input,
            )
        gemv = decode and self.pack_version == 2
        start, end = self.local_range(expert_map)
        result = ops.moe_compute_token_index_ep(
            topk_ids=topk_ids,
            num_experts=self.global_num_experts,
            start_expert_id=start,
            end_expert_id=end,
            graph_safe=decode,
            return_dense_expert_sizes=gemv,
        )
        inverse, order, counts, host_counts, rows = result[:5]
        dense = result[5] if gemv else None
        if decode:
            rows = topk_ids.numel()
        elif host_counts.sum() == 0:
            return self.empty_standard_output(x, output, residual)
        use_v4_w13 = output_dtype == torch.bfloat16 and is_v4_weight(weights.w13_weight)
        if quantized_input is None:
            padding = self.config.w13_k - x.shape[-1]
            padding_args = {"output_padding": padding} if padding else {}
            q, scale = ops.moe_expand_input_dynamic_scaled_int8(
                hidden_states=x,
                dst_to_src=order,
                dst_tokens=rows,
                topk=topk_ids.shape[-1],
                src_to_dst=inverse,
                output_format=0 if use_v4_w13 else int(gemv),
                check_valid=decode,
                **padding_args,
            )
        else:
            source, source_scale = quantized_input
            out_fmt = int(gemv)
            if type(source_scale) is int:
                if out_fmt == 0:
                    q, scale = expand_packed_routed_rows(
                        source, source_scale, inverse, rows, topk_ids.shape[-1]
                    )
                else:
                    q = source.new_empty((rows, self.hidden), dtype=torch.int8)
                    scale = source.new_empty(rows, dtype=torch.float32)
                    ops.moe_expand_input_ep(
                        hidden_states=source,
                        src_to_expert_row=inverse,
                        expand_tokens=rows,
                        topk=topk_ids.shape[-1],
                        output=q,
                        output_scale=scale,
                        packed_scale_offset=source_scale,
                        output_format=out_fmt,
                    )
            else:
                q = source.new_empty((rows, self.hidden), dtype=torch.int8)
                scale = source.new_empty(rows, dtype=torch.float32)
                ops.moe_expand_input_ep(
                    hidden_states=source,
                    src_to_expert_row=inverse,
                    expand_tokens=rows,
                    topk=topk_ids.shape[-1],
                    output=q,
                    input_scale=source_scale.reshape(-1),
                    output_scale=scale,
                    output_format=out_fmt,
                )
        selected_counts = counts if decode else host_counts
        if use_v4_w13 and q.ndim == 2 and q.is_contiguous() and q.shape[0] == rows:
            intermediate = eager_v4_fc1(weights, q, scale, counts, output_dtype)
        else:
            intermediate = self.gemm(
                weights,
                q,
                scale,
                "w13",
                selected_counts,
                output_dtype,
                decode=decode,
                dense=dense,
            )
        del q, scale
        workspace.release("input", "input_scale")
        q, scale = self._activation_quant(intermediate, order, decode, workspace)
        del intermediate
        workspace.release("gemm1", _INTERLEAVED)
        out = workspace.get("gemm2")
        self.gemm(
            weights,
            q,
            scale,
            "w2",
            selected_counts,
            output_dtype,
            decode=decode,
            dense=dense,
            order=order,
            output=out,
        )
        del q, scale
        workspace.release("input", "input_scale")
        if self.config.w2_n != self.hidden:
            out = out[:, : self.hidden].contiguous()
        return ops.moe_output_reduce_sum(
            input=out.view(x.shape[0], topk_ids.shape[-1], self.hidden),
            topk_weight=topk_weights,
            mask=inverse,
            scaling_factor=self.output_scale,
            output=output,
            extra_residual=residual,
        )

    def run_batched(self, x, weights, scale, counts, *, output, workspace):
        self.validate_batched_activation()
        x = x.reshape(-1, x.shape[-1])
        if x.shape[0] == 0:
            return output
        counts = counts.to(
            device=x.device, dtype=torch.int32, non_blocking=True
        ).contiguous()
        capacity = x.shape[0] // self.local_num_experts
        if x.shape[-1] != self.config.w13_k:
            x = torch.nn.functional.pad(x, (0, self.config.w13_k - x.shape[-1]))
        if x.dtype != torch.int8:
            x, scale = ops.scaled_int8_quant(x)
        elif scale is None:
            raise ValueError("INT8 dispatched activations require scales")
        if output.dtype == torch.bfloat16 and is_v4_weight(weights.w13_weight):
            starts = torch.arange(
                0, x.shape[0], capacity, device=x.device, dtype=torch.int32
            )
            layout = torch.stack((starts, starts + counts), dim=1)
            dense = ops.moe_make_padded_dense_tokens_per_experts(counts, capacity)
            w_scale = get_v4_weight_scale(weights.w13_weight)
            intermediate = torch.empty(
                (x.shape[0], int(w_scale.shape[-1])),
                device=x.device,
                dtype=output.dtype,
            )
            v4_fc1(
                x.contiguous(),
                weights.w13_weight,
                scale.reshape(-1).contiguous(),
                w_scale,
                layout,
                intermediate,
            )
        else:
            q, scale, dense = ops.moe_group_gemv_reformat_input_fused_dense(
                input=x,
                input_scales=scale.reshape(-1).contiguous(),
                expert_num_tokens=counts,
                max_num_tokens_per_expert=capacity,
            )
            intermediate = self.gemm(
                weights,
                q,
                scale,
                "w13",
                counts,
                output.dtype,
                decode=True,
                dense=dense,
            )
            del q, scale
        workspace.release("input", "input_scale")
        if self.config.activation in _SWIGLUOAI_ACTIVATIONS:
            q, scale = self._activation_quant(intermediate, None, True, workspace)
        else:
            if self.config.w2_k != self.intermediate:
                # Grouped GEMV reorders INT8 columns during quantization. Pad the
                # two BF16 halves before quantization to preserve that layout.
                intermediate = torch.nn.functional.pad(
                    intermediate.view(-1, 2, self.intermediate),
                    (0, self.config.w2_k - self.intermediate),
                ).flatten(1)
            q, scale = ops.moe_group_gemv_swiglu_quant(
                input=intermediate,
                expert_num_tokens=counts,
                max_num_tokens_per_expert=capacity,
                # The grouped kernel uses -1 to disable clamping.
                limit=-1.0 if self.limit is None else self.limit,
            )
        del intermediate
        workspace.release("gemm1", _INTERLEAVED)
        output_rows = output.reshape(-1, output.shape[-1])
        needs_crop = self.config.w2_n != self.hidden
        gemm_output = (
            workspace.get("gemm2", output_rows.shape[0]) if needs_crop else output_rows
        )
        self.gemm(
            weights,
            q,
            scale,
            "w2",
            counts,
            output.dtype,
            decode=True,
            dense=dense,
            output=gemm_output,
        )
        if needs_crop:
            output_rows.copy_(gemm_output[:, : self.hidden])
        return output

    def ixmm_nn_support_error(self, weights: MoEWeights) -> str | None:
        if self.selection.layout != "NN" or self.pack_version != 2:
            return (
                f"{self.name} ({self.weight_spec.format_id}) does not use "
                "IXMM-compatible NN weights"
            )
        return _w4a8_nn_grouped_support_error(self, weights)

    def prepare_ixmm_nn_weights(self, weights: MoEWeights) -> MoEWeights:
        return _prepare_ixmm_nn_weights(self, weights)

    def run_ixmm_fc1_act_quant(
        self,
        x: torch.Tensor,
        scale_x: torch.Tensor,
        weights: MoEWeights,
        group_layout: torch.Tensor,
        *,
        fc1_out: torch.Tensor,
        act_out: torch.Tensor,
        act_scale_out: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        return _run_ixmm_fc1_act_quant(
            self,
            x,
            scale_x,
            weights,
            group_layout,
            fc1_out=fc1_out,
            act_out=act_out,
            act_scale_out=act_scale_out,
        )


@register_moe_backend
class IxInferW4A8NNV1Backend(IxInferW4A8Backend):
    """BI150 NN/v1: row scales include the INT4 divisor and Graph GEMM consumes device counts."""

    name = "ixinfer_w4a8_nn_v1"
    priority = 40
    pack_version = 1
    supports_batched_experts = False
    supported_layouts = {"ivcore11": ("NN",)}
    default_group_size = -1
    weight_specs = {
        ("NN", -1): MoEWeightSpec("ixinfer_w4a8_nn_v1", "NN", torch.int8),
        ("NN", 128): MoEWeightSpec(
            "ixinfer_w4a8_nn_v1_group128",
            "NN",
            torch.int8,
            scale_group_size=128,
            alignment=128,
            min_k=256,
        ),
    }

    @classmethod
    def support_error(cls, config, selection):
        if config.local_num_experts < 2:
            return "IxInfer NN/v1 Graph GEMM requires at least two local experts"
        return super().support_error(config, selection)

    def run_batched(self, x, weights, scale, counts, *, output, workspace):
        raise NotImplementedError("IxInfer NN/v1 requires Standard expert activations")
