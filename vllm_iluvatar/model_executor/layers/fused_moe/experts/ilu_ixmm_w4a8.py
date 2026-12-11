# SPDX-License-Identifier: Apache-2.0
"""IxMM INT4/INT8 experts; counts and expert ranges stay on device."""

import inspect
from dataclasses import replace

import ixformer.inference.functions as ops
import torch

from vllm_iluvatar.model_executor.layers.fused_moe.activation import swiglustep_limit

from .ilu_compute_backend import (
    MoEComputeBackend,
    MoEWeights,
    MoEWeightSpec,
    register_moe_backend,
)

_IXMM_GROUPED_SWIGLU_ACTIVATIONS = ("silu", "swiglu")
_IXMM_GROUPED_SWIGLU_WIDTHS = (128, 256, 288, 512, 576, 1024, 1152, 2048, 2304)


def _load_ixmm_graph_group_gemm():
    from ixmm.gemm.i4_i8_fp16 import gemm_i4_i8_fp16_graph_group_v1

    return gemm_i4_i8_fp16_graph_group_v1


def _w4a8_nn_grouped_support_error(
    backend: MoEComputeBackend, weights: MoEWeights
) -> str | None:
    if weights.spec.layout != "NN" or weights.spec.format_id not in (
        "ixmm_w4a8_nn",
        "ixinfer_w4a8_nn_v2",
    ):
        return f"unsupported weight format {weights.spec.format_id!r}"
    cfg = backend.config
    if cfg.activation not in _IXMM_GROUPED_SWIGLU_ACTIVATIONS:
        return f"unsupported MoE activation {cfg.activation!r}"
    if cfg.apply_router_weight_on_input:
        return "apply_router_weight_on_input is not supported"
    if (
        cfg.w13_k != cfg.hidden
        or cfg.w2_n != cfg.hidden
        or cfg.w2_k != cfg.intermediate
    ):
        return "padded MoE dimensions are not supported"
    if cfg.intermediate not in _IXMM_GROUPED_SWIGLU_WIDTHS:
        return (
            "moe_group_gemm_swiglu_quant requires intermediate in "
            f"{_IXMM_GROUPED_SWIGLU_WIDTHS}, got {cfg.intermediate}"
        )
    expected_w13 = (cfg.local_num_experts, cfg.hidden, cfg.intermediate)
    expected_w2 = (cfg.local_num_experts, cfg.intermediate, cfg.hidden // 2)
    if tuple(weights.w13_weight.shape) != expected_w13:
        return (
            f"unexpected FC1 packed weight shape {tuple(weights.w13_weight.shape)}, "
            f"expected {expected_w13}"
        )
    if tuple(weights.w2_weight.shape) != expected_w2:
        return (
            f"unexpected FC2 packed weight shape {tuple(weights.w2_weight.shape)}, "
            f"expected {expected_w2}"
        )
    try:
        params = inspect.signature(ops.moe_group_gemm_swiglu_quant).parameters
    except (AttributeError, TypeError, ValueError) as exc:
        return (
            f"ixformer.moe_group_gemm_swiglu_quant unavailable or uninspectable ({exc})"
        )
    if "group_layout" not in params or "backend" not in params:
        return (
            "ixformer.moe_group_gemm_swiglu_quant lacks 3-column group_layout support"
        )
    try:
        backend._ixmm_fc1_gemm = _load_ixmm_graph_group_gemm()
    except (ImportError, AttributeError, OSError, RuntimeError) as exc:
        return str(exc)
    return None


def _prepare_ixmm_nn_weights(
    backend: MoEComputeBackend, weights: MoEWeights
) -> MoEWeights:
    error = backend.ixmm_nn_support_error(weights)
    if error is not None:
        raise ValueError(error)
    multiplier = weights.spec.code_multiplier
    w13_scale = weights.w13_weight_scale.reshape(
        backend.local_num_experts, 2 * backend.intermediate
    )
    w2_scale = weights.w2_weight_scale.reshape(
        backend.local_num_experts, backend.hidden
    )
    if multiplier != 1:
        w13_scale = w13_scale * multiplier
        w2_scale = w2_scale * multiplier
    return MoEWeights(
        IxMMW4A8Backend.weight_specs["NN"],
        weights.w13_weight,
        w13_scale.contiguous(),
        weights.w2_weight,
        w2_scale.contiguous(),
    )


def _run_ixmm_fc1_act_quant(
    backend: MoEComputeBackend,
    x: torch.Tensor,
    scale_x: torch.Tensor,
    weights: MoEWeights,
    group_layout: torch.Tensor,
    *,
    fc1_out: torch.Tensor,
    act_out: torch.Tensor,
    act_scale_out: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    fc1_gemm = getattr(backend, "_ixmm_fc1_gemm", None)
    if fc1_gemm is None:
        fc1_gemm = _load_ixmm_graph_group_gemm()
        backend._ixmm_fc1_gemm = fc1_gemm
    from vllm_iluvatar.models.deepseek_v41.perf_ivcore11.w13_v4 import (
        is_v4_weight,
        v4_fc1,
    )

    if is_v4_weight(weights.w13_weight):
        v4_fc1(
            x,
            weights.w13_weight,
            scale_x,
            weights.w13_weight_scale,
            group_layout,
            fc1_out,
        )
    else:
        fc1_gemm(
            x,
            weights.w13_weight,
            scale_x,
            weights.w13_weight_scale,
            group_layout,
            fc1_out,
            backend="cpp",
        )
    _ixmm_sq = getattr(backend, "_ixmm_swiglu_quant", None)
    if _ixmm_sq is None:
        try:
            from ixmm._C import swiglu_quant as _ixmm_sq
        except ImportError:
            _ixmm_sq = False
        backend._ixmm_swiglu_quant = _ixmm_sq
    if _ixmm_sq and group_layout.ndim == 2 and group_layout.shape[1] in (2, 3):
        _ixmm_sq(
            fc1_out,
            group_layout,
            act_out,
            act_scale_out,
            0,
            float(backend.limit) if backend.limit is not None else -1.0,
        )
    else:
        ops.moe_group_gemm_swiglu_quant(
            fc1_out,
            i8_output=act_out,
            output_scales=act_scale_out,
            limit=backend.limit,
            group_layout=group_layout,
            backend="ixformer_native",
        )
    return act_out, act_scale_out


@register_moe_backend
class IxMMW4A8Backend(MoEComputeBackend):
    name = "ixmm_w4a8"
    priority = 30
    supports_prequantized_int8 = True
    # activation_dynamic_scaled_int8 preserves plain SwiGLU when limit is None.
    requires_activation_limit = False
    supported_activations = ("silu", "swiglu", "swiglustep", "swigluoai_uninterleave")
    _N_ALIGNMENT = 128
    _K_ALIGNMENT = 64
    supported_layouts = {"ivcore11": ("NN",), "ivcore30": ("NN",)}
    weight_specs = {"NN": MoEWeightSpec("ixmm_w4a8_nn", "NN", torch.int8)}

    @classmethod
    def padded_config(cls, config):
        # Gate/up is fused along N; each half shares its width with W2 K.
        i = (config.intermediate + cls._K_ALIGNMENT - 1) // cls._K_ALIGNMENT
        w13_k = (config.hidden + cls._K_ALIGNMENT - 1) // cls._K_ALIGNMENT
        w2_n = (config.hidden + cls._N_ALIGNMENT - 1) // cls._N_ALIGNMENT
        return replace(
            config,
            intermediate=i * cls._K_ALIGNMENT,
            w13_k_padded=w13_k * cls._K_ALIGNMENT,
            w2_n_padded=w2_n * cls._N_ALIGNMENT,
        )

    @classmethod
    def dimension_error(cls, config, layout):
        if min(config.w13_k, config.w2_n) < config.hidden:
            return "ixmm_w4a8 runtime hidden dimensions are smaller than logical hidden"
        for projection, n, k in (
            ("w13", 2 * config.intermediate, config.w13_k),
            ("w2", config.w2_n, config.w2_k),
        ):
            if n % cls._N_ALIGNMENT or k % cls._K_ALIGNMENT:
                return (
                    f"ixmm_w4a8 requires {projection} N % {cls._N_ALIGNMENT} == 0 "
                    f"and K % {cls._K_ALIGNMENT} == 0; got N={n}, K={k}"
                )
        return None

    @classmethod
    def support_error(cls, config, selection):
        error = super().support_error(config, selection)
        if error is not None or config.activation != "swigluoai_uninterleave":
            return error
        for name, expected in (("limit", 7.0), ("alpha", 1.702), ("beta", 1.0)):
            value = getattr(config, name)
            if value is not None and float(value) != expected:
                return f"IxMM SwiGLU-OAI INT8 requires {name}={expected}, got {value}"
        return None

    def __init__(self, config, selection):
        super().__init__(config, selection)
        if config.activation == "swiglustep":
            self.limit = swiglustep_limit(self.limit)

    def _swiglustep_quant(self, intermediate):
        activated = ops.swiglustep_and_mul(input=intermediate, limit=self.limit)
        return ops.scaled_int8_quant(activated)

    def _swigluoai_quant(self, intermediate):
        # IxMM W13 produces two contiguous halves, while the INT8 op
        # consumes interleaved gate/up pairs.
        gate, up = intermediate.chunk(2, dim=-1)
        interleaved = torch.stack((gate, up), dim=-1).flatten(1)
        return ops.activation_swigluoai_dynamic_scaled_int8(
            input=interleaved, output_format=0
        )

    @property
    def supports_batched_experts(self) -> bool:
        # The padded expert layout builder is provided by the ivcore30 backend.
        return self.selection.arch == "ivcore30"

    def gemm(self, weights, x, scale, prefix, layout, output=None, mode=None):
        weight = getattr(weights, prefix + "_weight")
        if prefix == "w13":
            from vllm_iluvatar.models.deepseek_v41.perf_ivcore11.w13_v4 import (
                is_v4_weight,
                v4_fc1,
            )

            if is_v4_weight(weight):
                w_scale = getattr(weights, prefix + "_weight_scale").flatten(1)
                if output is None:
                    output = torch.empty(
                        (x.shape[0], w_scale.shape[-1]),
                        device=x.device,
                        dtype=torch.bfloat16,
                    )
                return v4_fc1(
                    x, weight, scale.reshape(-1).contiguous(), w_scale, layout, output
                )
        return ops.moe_w4a8_group_gemm_ixmm(
            a=x,
            scale_a=scale.reshape(-1).contiguous(),
            weight=getattr(weights, prefix + "_weight"),
            weight_scale=getattr(weights, prefix + "_weight_scale").flatten(1),
            group_layout=layout,
            output=output,
            backend="ixmm",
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
        if x.shape[0] == 0:
            return self.empty_standard_output(x, output, residual)
        k = topk_ids.shape[-1]
        start, end = self.local_range(expert_map)
        layout = workspace.get("layout")
        mapping = workspace.get("mapping")
        inverse, _, routing_weights, offsets, _, valid = (
            ops.moe_compute_token_index_ep_packed(
                topk_ids=topk_ids.to(torch.int32),
                num_experts=self.global_num_experts,
                start_expert_id=start,
                end_expert_id=end,
                topk_weights=topk_weights,
                graph_safe=True,
                group_layout=layout,
                packed_to_expert_row=mapping,
            )
        )
        padded_hidden = self.config.w13_k != self.hidden
        q = (
            torch.empty(
                (topk_ids.numel(), self.hidden), device=x.device, dtype=torch.int8
            )
            if padded_hidden
            else workspace.get("input")
        )
        scale = workspace.get("input_scale").reshape(-1)
        # BI150 uses the separate quantize and EP expand kernels.
        if self.selection.arch == "ivcore11" and quantized_input is None:
            quantized_input = ops.scaled_int8_quant(x)
        if quantized_input is None:
            ops.moe_expand_input_ep_dynamic_scaled_int8(x, inverse, q, scale, topk=k)
        else:
            source, source_scale = quantized_input
            packed = type(source_scale) is int
            ops.moe_expand_input_ep(
                hidden_states=source,
                src_to_expert_row=inverse,
                expand_tokens=topk_ids.numel(),
                topk=k,
                output=q,
                output_scale=scale,
                input_scale=None if packed else source_scale,
                packed_scale_offset=source_scale if packed else None,
            )
        if padded_hidden:
            q = torch.nn.functional.pad(q, (0, self.config.w13_k - self.hidden))
        intermediate = workspace.get("gemm1")
        self.gemm(weights, q, scale, "w13", layout, intermediate)
        del q, scale
        workspace.release("input", "input_scale")
        if self.config.activation == "swiglustep":
            q, scale = self._swiglustep_quant(intermediate)
        elif self.config.activation == "swigluoai_uninterleave":
            q, scale = self._swigluoai_quant(intermediate)
        else:
            q, scale = ops.activation_dynamic_scaled_int8(
                input=intermediate,
                act_type="swiglu",
                output_format=0,
                expand_tokens_gpu=valid,
                limit=self.limit,
            )
        del intermediate
        workspace.release("gemm1")
        out = workspace.get("gemm2")
        self.gemm(weights, q, scale, "w2", layout, out)
        del q, scale
        workspace.release("input", "input_scale")
        if self.config.w2_n != self.hidden:
            out = out[:, : self.hidden].contiguous()
        return ops.moe_output_reduce_sum_ep(
            input=out,
            token_row_offsets=offsets,
            weights=routing_weights,
            scaling_factor=self.output_scale,
            output=output,
            extra_residual=residual,
            packed_to_expert_row=mapping,
        )

    def run_batched(self, x, weights, scale, counts, *, output, workspace):
        x = x.reshape(-1, x.shape[-1])
        if not counts.is_cuda:
            raise ValueError("IxMM batched experts require device token counts")
        counts = counts.to(torch.int32).reshape(-1).contiguous()
        capacity = x.shape[0] // self.local_num_experts
        if x.shape[-1] != self.config.w13_k:
            x = torch.nn.functional.pad(x, (0, self.config.w13_k - x.shape[-1]))
        if x.dtype != torch.int8:
            x, scale = ops.scaled_int8_quant(x)
        elif scale is None:
            raise ValueError("INT8 dispatched activations require scales")
        layout = ops.moe_make_padded_dense_tokens_per_experts_fp8(
            expert_num_tokens=counts,
            max_num_tokens_per_expert=capacity,
            group_layout=workspace.get("layout"),
        )
        intermediate = workspace.get("gemm1")
        self.gemm(weights, x, scale, "w13", layout, intermediate)
        if self.config.activation == "swiglustep":
            q, scale = self._swiglustep_quant(intermediate)
        elif self.config.activation == "swigluoai_uninterleave":
            q, scale = self._swigluoai_quant(intermediate)
        else:
            q, scale = ops.moe_group_gemm_swiglu_quant(
                input=intermediate,
                expert_num_tokens=counts,
                max_num_tokens_per_expert=capacity,
                limit=self.limit,
            )
        del intermediate
        workspace.release("gemm1")
        output_rows = output.reshape(-1, output.shape[-1])
        needs_crop = self.config.w2_n != self.hidden
        gemm_output = workspace.get("gemm2") if needs_crop else output_rows
        self.gemm(weights, q, scale, "w2", layout, gemm_output)
        if needs_crop:
            output_rows.copy_(gemm_output[:, : self.hidden])
        return output

    def ixmm_nn_support_error(self, weights: MoEWeights) -> str | None:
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
