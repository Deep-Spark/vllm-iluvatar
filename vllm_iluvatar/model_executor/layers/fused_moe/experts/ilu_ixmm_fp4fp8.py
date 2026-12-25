# SPDX-License-Identifier: Apache-2.0
"""FP4/FP8 local experts using IxFormer primitives, with device-only routing."""

import inspect
from functools import cache

import ixformer.inference.functions as ops
import torch
from vllm.logger import init_logger
from vllm.utils.func_utils import supports_kw

from .ilu_compute_backend import (
    ROUTED_PACKED_TAG,
    MoEComputeBackend,
    MoEWeightSpec,
    PackedSharedResidual,
    get_compute_extension,
    register_moe_backend,
)

logger = init_logger(__name__)

_SWIGLUSTEP_ZERO_INVALID_SUPPORTED: bool | None = None


@cache
def _supports_split_gemv_tiles(route) -> bool:
    """Old ixformer versions accept only the original layout arguments."""
    try:
        return "split_gemv_tiles" in inspect.signature(route).parameters
    except (TypeError, ValueError):
        return False


def _swiglustep_supports_zero_invalid() -> bool:
    global _SWIGLUSTEP_ZERO_INVALID_SUPPORTED
    if _SWIGLUSTEP_ZERO_INVALID_SUPPORTED is None:
        fn = getattr(ops, "swiglustep_dynamic_scaled_fp8", None)
        try:
            _SWIGLUSTEP_ZERO_INVALID_SUPPORTED = (
                fn is not None and "zero_invalid" in inspect.signature(fn).parameters
            )
        except (TypeError, ValueError):
            _SWIGLUSTEP_ZERO_INVALID_SUPPORTED = False
    return _SWIGLUSTEP_ZERO_INVALID_SUPPORTED


# MiniMax-M3 stores gate and up as packed halves and names the activation after
# that layout; the ixformer op reads the same packing, so no interleave step
# stands between GEMM1 and it. Unlike ivcore11's INT8 counterpart it takes the
# three coefficients as arguments, so any checkpoint's values are runnable.
_SWIGLUOAI = "swigluoai_uninterleave"
_SWIGLUOAI_DEFAULTS = {"alpha": 1.702, "beta": 1.0}

# Above this many expanded rows the sort pays for itself: ixmm schedules heavy
# experts first, and the imbalance only matters once the GEMMs are large
# enough. The bound is the one the pre-backend MXFP4 path measured.
_SKIP_SORT_MAX_ROWS = 256

# Grouped-GEMM tiling for DeepSeek-V4.1's decode step. Mode 1 is a win only for
# that model's shape, so the guard is the shape itself rather than a model name.
_V41_DECODE = {"max_rows": 768, "hidden": 5120, "top_k": 6}
# GLM-5.4 FP4xFP8 decode under EP=16 (up to 128 global reqs * 6 = 768 tokens * 8 = 6144 rows):
# mode=1 (1-kernel F4F8GraphTile small_m) loops BMO for any m and cuts ~25-33 us/layer vs mode=0.
_GLM54_DECODE = {"max_rows": 8192, "hidden": 6144, "top_k": 8}


def expand_routed_fp8(
    expand,
    hidden_states: torch.Tensor,
    dst_to_src: torch.Tensor,
    top_k: int,
    src_to_dst: torch.Tensor,
    *,
    quantize_before_expand: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Leave scatter eligibility to IxFormer once the map is worth passing."""
    # On TG300 the optional map adds ~3 us of eager argument checks at 16/128
    # rows. By 256 rows that cost is hidden by the GPU work.
    if (
        quantize_before_expand
        and hidden_states.shape[0] >= 256
        and supports_kw(expand, "src_to_dst")
    ):
        return expand(hidden_states, dst_to_src, top_k, src_to_dst=src_to_dst)
    return expand(hidden_states, dst_to_src, top_k)


@cache
def _supports_row_offset(fn) -> bool:
    try:
        return "extra_residual_row_offset" in inspect.signature(fn).parameters
    except (TypeError, ValueError):
        return False


@register_moe_backend
class IxMMFP4FP8Backend(MoEComputeBackend):
    name = "ixmm_fp4fp8"
    priority = 10
    supported_layouts = {"ivcore30": ("fp4fp8",)}
    weight_specs = {
        "fp4fp8": MoEWeightSpec(
            "ixmm_fp4fp8", "fp4fp8", torch.uint8, scale_group_size=256, alignment=32
        )
    }
    activation_dtype = torch.float8_e4m3fn
    standard_layout_columns = 3
    requires_contiguous_experts = False
    prefer_hybrid_ep = False
    supported_batched_activations = ("silu", "swiglu", "swiglustep")
    supported_activations = ("silu", "swiglu", "swiglustep", _SWIGLUOAI)
    requires_activation_limit = False
    supports_prequantized_fp8 = True

    # [ILU override] MoEComputeBackend.standard_layout_width -- delta: a third
    # column means ``[start, end, expert_id]`` sorted by descending token
    # count; two means ``[start, end]`` in natural expert order, which skips
    # the sort kernel. Only a model that opted in may ask, and only for a
    # batch small enough that the scheduling gain cannot repay the sort.
    def standard_layout_width(self, rows, skip_sort):
        # For GLM-5.4 under mode=1, descending-load cols=3 prevents hot-expert
        # tail stalls (+35..100us/layer at C=64/128), and ixformer now fuses the
        # cols=3 sort directly inside token_index_ep_group_layout with zero extra launch.
        extension = get_compute_extension(self.name)
        if extension is not None:
            return extension.standard_layout_width(self, rows, skip_sort)
        return 2 if skip_sort and rows <= _SKIP_SORT_MAX_ROWS else 3

    def _expand_quantized_q(self, workspace):
        """ixformer expand writes logical hidden; workspace ``input`` is ``w13_k``.

        Unpack / packed expand leave inactive rows untouched, so a padded
        hidden width needs a zeroed logical buffer before the later K pad.
        """
        q = workspace.get("input")
        if q.shape[-1] == self.hidden:
            return q
        return q.new_zeros((q.shape[0], self.hidden))

    def _run_extension(self):
        """DP8 copies still assume runtime hidden equals the logical width."""
        extension = get_compute_extension(self.name)
        if extension is None:
            return None
        if self.config.w13_k != self.hidden or self.config.w2_n != self.hidden:
            return None
        return extension

    @classmethod
    def padded_config(cls, config):
        from vllm_iluvatar.model_executor.layers.quantization.common.moe_compute_binding import (
            pad_ixmm_fp4fp8_config,
        )

        return pad_ixmm_fp4fp8_config(config)

    @classmethod
    def dimension_error(cls, config, layout):
        """GEMM alignment applies to the runtime projections, not logical hidden.

        Loaders may keep an unaligned logical hidden / intermediate and pad K
        or N on the packed contract. Checking ``config.hidden % 32`` would
        reject a legal pad such as hidden 624 -> 768.
        """
        spec = cls.weight_specs[layout]
        if min(config.w13_k, config.w2_n) < config.hidden:
            return (
                f"{cls.name} runtime hidden dimensions are smaller than logical hidden"
            )
        if config.w2_k < config.intermediate:
            return f"{cls.name} w2 K is smaller than the logical intermediate width"
        for projection, n, k in (
            ("w13", 2 * config.intermediate, config.w13_k),
            ("w2", config.w2_n, config.w2_k),
        ):
            if n % spec.alignment or k % spec.alignment:
                return (
                    f"{cls.name} requires {projection} N and K aligned to "
                    f"{spec.alignment}; got N={n}, K={k}"
                )
        return None

    @classmethod
    def support_error(cls, config, selection):
        error = super().support_error(config, selection)
        if error is None and config.activation == _SWIGLUOAI and config.limit is None:
            # The other activations treat a missing limit as "no clamp"; this
            # one has no unclamped form.
            return f"{cls.name} requires a clamp limit for {_SWIGLUOAI}"
        return error

    @staticmethod
    def _decode_mode(rows, hidden, top_k):
        """Grouped-GEMM tile mode for this step, or ``None`` to auto-select."""
        from vllm_iluvatar import envs

        v41_matches = rows <= _V41_DECODE["max_rows"] and (hidden, top_k) == (
            _V41_DECODE["hidden"],
            _V41_DECODE["top_k"],
        )
        if envs.VLLM_ILU_V41_DECODE_MOE_MODE1 and v41_matches:
            return 1
        glm54_matches = rows <= _GLM54_DECODE["max_rows"] and (hidden, top_k) == (
            _GLM54_DECODE["hidden"],
            _GLM54_DECODE["top_k"],
        )
        if envs.VLLM_ILU_GLM_DECODE_MOE_MODE1 and glm54_matches:
            return 1
        return None

    def _activation_quant(self, intermediate, order, fp8_output=None):
        """GEMM1 output -> activation -> per-token FP8 for GEMM2."""
        if self.config.activation == _SWIGLUOAI:
            return ops.swigluoai_uninterleave_dynamic_scaled_fp8(
                intermediate,
                order,
                float(self.limit),
                **{
                    name: float(getattr(self.config, name) or default)
                    for name, default in _SWIGLUOAI_DEFAULTS.items()
                },
                fp8_output=fp8_output,
            )
        if self.config.activation == "swiglustep" or self.limit is None:
            # group_gemm_fp4 only reads active [start, end) rows where dst_to_src >= 0;
            # skipping dead-row zero fill avoids writing ~93.75% unused tail at EP=16.
            kwargs: dict[str, object] = {"fp8_output": fp8_output}
            if _swiglustep_supports_zero_invalid():
                kwargs["zero_invalid"] = False
            return ops.swiglustep_dynamic_scaled_fp8(
                intermediate,
                order,
                float(self.limit or 0.0),
                **kwargs,
            )
        return ops.swiglu_limit_dynamic_scaled_fp8(
            intermediate, order, float(self.limit), fp8_output=fp8_output
        )

    def gemm(self, weights, x, scale, prefix, layout, output=None, mode=None):
        extension = get_compute_extension(self.name)
        if extension is not None:
            return extension.gemm(
                self, weights, x, scale, prefix, layout, output=output, mode=mode
            )
        return ops.group_gemm_fp4(
            a=x,
            scale_a=scale,
            weight=getattr(weights, prefix + "_weight"),
            scale_weight=getattr(weights, prefix + "_weight_scale"),
            group_layout=layout,
            output=output,
            backend="ixmm",
            mode=mode,
        )

    @property
    def supports_packed_residual(self) -> bool:
        return _supports_row_offset(ops.moe_gather_output_reduce_sum)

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
        extension = self._run_extension()
        if extension is not None:
            return extension.run_standard(
                self,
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
        if x.shape[0] == 0:
            return self.empty_standard_output(x, output, residual)
        layout = workspace.get("layout")
        tag = (
            quantized_input[2]
            if quantized_input is not None and len(quantized_input) == 3
            else None
        )
        routed_packed = tag == ROUTED_PACKED_TAG or isinstance(
            tag, PackedSharedResidual
        )
        from vllm_iluvatar import envs

        mode = self._decode_mode(topk_ids.numel(), self.hidden, topk_ids.shape[-1])
        # Both projections consume the same layout. Only paired GEMV can
        # handle multiple independent row ranges for the same expert.
        # Keep split_gemv_tiles opt-in until locked ixformer bounds expanded
        # slot counts in group_layout.cuh without adding a host sync.
        layout_options = {}
        if (
            envs.VLLM_ILU_MOE_SPLIT_GEMV_TILES
            and mode == 1
            and w13_gemm_mode in (None, 1)
            and layout is not None
            and layout.shape[1] == 3
        ):
            route = (
                ops.moe_ep_unpack_index_expand_fp8
                if routed_packed
                else ops.moe_compute_token_index_ep_group_layout
            )
            if _supports_split_gemv_tiles(route):
                layout_options["split_gemv_tiles"] = True
        if routed_packed:
            source, source_scale, _ = quantized_input
            q = self._expand_quantized_q(workspace)
            scale = workspace.get("input_scale").reshape(-1)
            logger.info_once(
                "IxMMFP4FP8Backend: using 2-kernel moe_ep_unpack_index_expand_fp8"
            )
            topk_weights, inverse, order, layout, q, scale = (
                ops.moe_ep_unpack_index_expand_fp8(
                    source.view(torch.int8),
                    source_scale,
                    topk_ids.shape[-1],
                    0,
                    self.local_num_experts,
                    expert_map=expert_map,
                    group_layout=layout,
                    topk_weights_out=topk_weights,
                    q_out=q,
                    scale_out=scale,
                    **layout_options,
                )
            )
        else:
            inverse, order, layout = ops.moe_compute_token_index_ep_group_layout(
                topk_ids,
                0,
                self.local_num_experts,
                expert_map=expert_map,
                group_layout=layout,
                **layout_options,
            )
            if quantized_input is None:
                q, scale = expand_routed_fp8(
                    ops.moe_expand_input_dynamic_scaled_fp8,
                    x,
                    order,
                    topk_ids.shape[-1],
                    inverse,
                    quantize_before_expand=self.config.quantize_before_expand,
                )
            elif type(quantized_input[1]) is int or (
                quantized_input[0].is_contiguous()
                and quantized_input[1].is_contiguous()
            ):
                # The native byte copy visits only local routes, preserving either
                # the routed packet's inline scale or separate gathered FP8 scales.
                source, source_scale = quantized_input[0], quantized_input[1]
                packed = type(source_scale) is int
                q = self._expand_quantized_q(workspace)
                scale = workspace.get("input_scale").reshape(-1)
                if (
                    packed
                    and (source_scale % 16) == 0
                    and (source.shape[1] % 16) == 0
                    and hasattr(ops, "moe_ep_expand_packed_fp8_persistent")
                ):
                    logger.info_once(
                        "IxMMFP4FP8Backend: using moe_ep_expand_packed_fp8_persistent"
                    )
                    ops.moe_ep_expand_packed_fp8_persistent(
                        source.view(torch.int8),
                        order,
                        layout,
                        q,
                        scale,
                        source_scale,
                        topk_ids.shape[-1],
                    )
                else:
                    ops.moe_expand_input_ep(
                        hidden_states=source.view(torch.int8),
                        src_to_expert_row=inverse,
                        expand_tokens=topk_ids.numel(),
                        topk=topk_ids.shape[-1],
                        output=q.view(torch.int8),
                        output_scale=scale,
                        input_scale=None if packed else source_scale,
                        packed_scale_offset=source_scale if packed else None,
                    )
            else:
                from ..ilu_fp8_packed_dispatch import expand_prequantized_input

                q, scale = expand_prequantized_input(
                    quantized_input[0], quantized_input[1], order, topk_ids.shape[-1]
                )
        if q.shape[-1] < self.config.w13_k:
            q = torch.nn.functional.pad(q, (0, self.config.w13_k - q.shape[-1]))
        intermediate = workspace.get("gemm1")
        self.gemm(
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
        # Only clamped SwiGLU accepts a wider output and zeroes its tail.
        # SwiGLUStep and SwiGLU-OAI require the exact logical output width.
        fp8_output = None
        if (
            padded_k > self.intermediate
            and self.limit is not None
            and self.config.activation not in ("swiglustep", _SWIGLUOAI)
        ):
            fp8_output = torch.empty(
                (intermediate.shape[0], padded_k),
                dtype=self.activation_dtype,
                device=intermediate.device,
            )
        q, scale = self._activation_quant(intermediate, order, fp8_output)
        del intermediate
        workspace.release("gemm1")
        if q.shape[-1] < padded_k:
            q = torch.nn.functional.pad(q, (0, padded_k - q.shape[-1]))
        out = workspace.get("gemm2")
        self.gemm(weights, q, scale, "w2", layout, out, mode=mode)
        del q, scale
        workspace.release("input", "input_scale")
        if out.shape[-1] != self.hidden:
            out = out[:, : self.hidden].contiguous()
        gather_kwargs = {}
        if isinstance(tag, PackedSharedResidual):
            # Join only after W2. Unmodified ixformer versions receive no new keyword.
            residual = tag.join()
            gather_kwargs["extra_residual_row_offset"] = tag.row_offset
        return ops.moe_gather_output_reduce_sum(
            out,
            topk_weights.float().contiguous(),
            inverse,
            output=output,
            extra_residual=residual,
            scaling_factor=self.output_scale,
            **gather_kwargs,
        )

    def _w2_padded_k(self, weights) -> int:
        extension = get_compute_extension(self.name)
        if extension is None:
            return weights.w2_weight.shape[1] * 2
        return extension._w2_padded_k(weights)

    def _run_standard_block(self, *args, **kwargs):
        extension = get_compute_extension(self.name)
        if extension is None:
            raise RuntimeError("No compute extension is registered for block execution")
        return extension._run_standard_block(self, *args, **kwargs)

    def run_compact_nsplit_rs(self, *args, **kwargs):
        extension = get_compute_extension(self.name)
        if extension is None:
            raise RuntimeError(
                "No compute extension is registered for compact execution"
            )
        return extension.run_compact_nsplit_rs(self, *args, **kwargs)

    def run_compact_replay(self, *args, **kwargs):
        extension = get_compute_extension(self.name)
        if extension is None:
            raise RuntimeError(
                "No compute extension is registered for compact replay execution"
            )
        return extension.run_compact_replay(self, *args, **kwargs)

    def run_t3_ce_2half_rs(self, *args, **kwargs):
        extension = get_compute_extension(self.name)
        if extension is None:
            raise RuntimeError("No compute extension is registered for split execution")
        return extension.run_t3_ce_2half_rs(self, *args, **kwargs)

    def run_batched(self, x, weights, scale, counts, *, output, workspace):
        extension = self._run_extension()
        if extension is not None:
            return extension.run_batched(
                self, x, weights, scale, counts, output=output, workspace=workspace
            )
        experts = self.local_num_experts
        x = x.reshape(-1, x.shape[-1])
        capacity = x.shape[0] // experts
        counts = counts.to(device=x.device, dtype=torch.int32).reshape(-1).contiguous()
        if x.shape[-1] < self.config.w13_k:
            x = torch.nn.functional.pad(x, (0, self.config.w13_k - x.shape[-1]))
        if x.dtype != torch.float8_e4m3fn:
            quant = workspace.get("input")
            scales = workspace.get("input_scale")
            x, scale = ops.dynamic_scaled_fp8_quant(quant, x, scales)
        elif scale is None:
            raise ValueError("FP8 dispatched activations require scales")
        layout = ops.moe_make_padded_dense_tokens_per_experts_fp8(
            expert_num_tokens=counts,
            max_num_tokens_per_expert=capacity,
            group_layout=workspace.get("layout"),
        )
        intermediate = workspace.get("gemm1")
        self.gemm(weights, x, scale.reshape(-1), "w13", layout, intermediate)
        q, scale = ops.moe_group_gemv_swiglu_quant_fp8(
            input=intermediate,
            expert_num_tokens=counts,
            max_num_tokens_per_expert=capacity,
            act_type="swiglustep"
            if self.config.activation == "swiglustep"
            else "swiglu",
            limit=self.limit,
        )
        del intermediate
        workspace.release("gemm1")
        padded_k = weights.w2_weight.shape[1] * 2
        if q.shape[-1] != padded_k:
            q = torch.nn.functional.pad(q, (0, padded_k - q.shape[-1]))
        output_rows = output.reshape(-1, output.shape[-1])
        needs_crop = self.config.w2_n != self.hidden
        gemm_output = workspace.get("gemm2") if needs_crop else output_rows
        self.gemm(
            weights,
            q,
            scale.reshape(-1),
            "w2",
            layout,
            gemm_output,
        )
        if needs_crop:
            output_rows.copy_(gemm_output[:, : self.hidden])
        return output


@register_moe_backend
class IxMMMXFP4FP8Backend(IxMMFP4FP8Backend):
    """Reuse FP8 routing and clamped SwiGLU with original per-32 MX scales."""

    name = "ixmm_mxfp4fp8"
    priority = 11
    supported_layouts = {"ivcore30": ("mxfp4fp8",)}
    weight_specs = {
        "mxfp4fp8": MoEWeightSpec(
            name,
            "mxfp4fp8",
            torch.uint8,
            torch.uint8,
            scale_group_size=32,
            alignment=64,
        )
    }

    @classmethod
    def padded_config(cls, config):
        from vllm_iluvatar.model_executor.layers.quantization.common.moe_compute_binding import (
            pad_ixmm_mxfp4fp8_k_config,
        )

        return pad_ixmm_mxfp4fp8_k_config(
            config, cls.weight_specs["mxfp4fp8"].alignment
        )

    @classmethod
    def dimension_error(cls, config, layout):
        """Loader and checkpoint geometry stay on the spec alignment.

        ``dimension_error`` on the parent only checks runtime N/K. After
        ``padded_config`` pads W2 K, ``intermediate=96`` would otherwise pass
        even though ``Mxfp4ToIxMMMXFP4FP8Loader`` still requires 64.
        """
        spec = cls.weight_specs[layout]
        if config.hidden % spec.alignment or config.intermediate % spec.alignment:
            return (
                f"{cls.name} requires hidden and intermediate aligned to "
                f"{spec.alignment}; got hidden={config.hidden}, "
                f"intermediate={config.intermediate}"
            )
        return super().dimension_error(config, layout)

    @staticmethod
    def _decode_mode(rows, hidden, top_k):
        # Use ixformer's automatic per-32 tile selection based on total rows.
        return None

    def gemm(self, weights, x, scale, prefix, layout, output=None, mode=None):
        return ops.group_gemm_mxfp4_fp8(
            x,
            scale,
            getattr(weights, prefix + "_weight"),
            getattr(weights, prefix + "_weight_scale"),
            layout,
            output,
            backend="ixmm",
            mode=mode,
        )
