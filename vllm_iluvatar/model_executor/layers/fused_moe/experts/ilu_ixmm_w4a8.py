# SPDX-License-Identifier: Apache-2.0
"""IxMM INT4/INT8 experts; counts and expert ranges stay on device."""

import inspect
import weakref
from dataclasses import replace
from typing import Any

import ixformer.inference.functions as ops
import torch
from vllm.logger import init_logger

from vllm_iluvatar.model_executor.layers.fused_moe.activation import swiglustep_limit
from vllm_iluvatar.model_executor.layers.fused_moe.ilu_int8_packed_prefill_dispatch import (
    DECODE_INDEX_MAX_TOKENS,
)

from .ilu_compute_backend import (
    MoEComputeBackend,
    MoEWeights,
    MoEWeightSpec,
    register_moe_backend,
)

logger = init_logger(__name__)

_IXMM_GROUPED_SWIGLU_ACTIVATIONS = ("silu", "swiglu")
_IXMM_GROUPED_SWIGLU_WIDTHS = (128, 256, 288, 512, 576, 1024, 1152, 2048, 2304)
_IXFORMER_GROUPED_SWIGLU_WIDTHS = (128, 256, 512, 1024, 2048, 2304)
_V4_MAX_EXPERTS = 4096
_V4_MIN_K = 256
_V4_MAX_K = 131008
_UINT32_MAX = (1 << 32) - 1

_V4_WEIGHT_REGISTRY: dict[
    int, tuple[weakref.ref[torch.Tensor], torch.Tensor, int, tuple[int, int]]
] = {}
_V5_WORKSPACE_CACHE: dict[int, torch.Tensor] = {}
_V5_OPS_CACHE: dict[int, tuple[Any, Any] | None] = {}


def _load_ixmm_graph_group_gemm():
    from ixmm.gemm.i4_i8_fp16 import gemm_i4_i8_fp16_graph_group_v1

    return gemm_i4_i8_fp16_graph_group_v1


def _load_ixmm_v4_ops():
    try:
        from ixmm.gemm.i4_i8_fp16 import (
            gemm_i4_i8_fp16_graph_group_v4,
            pack_w4a8_tiled_weight,
        )
    except (ImportError, AttributeError, OSError, RuntimeError):
        return None
    return gemm_i4_i8_fp16_graph_group_v4, pack_w4a8_tiled_weight


def _load_ixmm_v5_ops(device: torch.device | None = None):
    if not torch.cuda.is_available():
        return None
    dev_idx = (
        int(device.index)
        if device is not None and device.index is not None
        else int(torch.cuda.current_device())
    )
    if dev_idx in _V5_OPS_CACHE:
        return _V5_OPS_CACHE[dev_idx]
    try:
        from ixmm.gemm.i4_i8_fp16 import (
            gemm_i4_i8_fp16_graph_group_v5,
            gemm_i4_i8_fp16_graph_group_v5_workspace_size,
        )

        with torch.cuda.device(dev_idx):
            ws_bytes = int(gemm_i4_i8_fp16_graph_group_v5_workspace_size())
        result = (
            (gemm_i4_i8_fp16_graph_group_v5, gemm_i4_i8_fp16_graph_group_v5_workspace_size)
            if ws_bytes > 0
            else None
        )
    except (ImportError, AttributeError, OSError, RuntimeError):
        result = None
    _V5_OPS_CACHE[dev_idx] = result
    return result


def _get_v5_workspace(device: torch.device) -> torch.Tensor:
    dev_idx = (
        int(device.index)
        if device.index is not None
        else int(torch.cuda.current_device())
    )
    ws = _V5_WORKSPACE_CACHE.get(dev_idx)
    if ws is None:
        v5_ops = _load_ixmm_v5_ops(device)
        assert v5_ops is not None, "IXMM V5 FC1 op unavailable"
        _, ws_size_fn = v5_ops
        with torch.cuda.device(dev_idx):
            ws_bytes = int(ws_size_fn())
        ws = torch.zeros(ws_bytes, dtype=torch.uint8, device=device)
        _V5_WORKSPACE_CACHE[dev_idx] = ws
    return ws


def can_use_v5_fc1(
    w: torch.Tensor | None, dtype: torch.dtype = torch.bfloat16
) -> bool:
    """Return True iff IXMM V5 FC1 (TG-300 ivcore30, canonical NN weight) is usable."""
    if (
        dtype != torch.bfloat16
        or w is None
        or not w.is_cuda
        or not w.is_contiguous()
        or w.ndim != 3
        or w.dtype != torch.int8
        or is_v4_weight(w)
    ):
        return False
    k = int(w.shape[1])
    n = int(w.shape[2]) * 2
    if k < 256 or k % 128 != 0 or n <= 0 or n % 256 != 0:
        return False
    return _load_ixmm_v5_ops(w.device) is not None


def v5_fc1(
    x: torch.Tensor,
    w: torch.Tensor,
    scale_x: torch.Tensor,
    scale_w: torch.Tensor,
    group_layout: torch.Tensor,
    out: torch.Tensor,
) -> torch.Tensor:
    v5_ops = _load_ixmm_v5_ops(w.device)
    assert v5_ops is not None, "IXMM V5 FC1 op unavailable"
    v5_gemm, _ = v5_ops
    ws = _get_v5_workspace(w.device)
    v5_gemm(x, w, scale_x, scale_w, group_layout, out, ws)
    return out


def _load_ixmm_swiglu_quant():
    try:
        from ixmm.fused.swiglu_quant import swiglu_quant
    except (ImportError, AttributeError, OSError, RuntimeError):
        return None
    return swiglu_quant


def _v4_weight_fingerprint(w: torch.Tensor) -> tuple[int, int]:
    """Cheap positional checksum to detect in-place weight overwrites."""
    if w.numel() == 0:
        return (0, 0)
    flat = w.detach().reshape(-1, w.shape[-1]).view(torch.uint8)
    row_sums = flat.sum(dim=-1, dtype=torch.int64)
    col_sums = flat.sum(dim=0, dtype=torch.int64)
    row_idx = torch.arange(1, row_sums.numel() + 1, device=w.device, dtype=torch.int64)
    col_idx = torch.arange(1, col_sums.numel() + 1, device=w.device, dtype=torch.int64)
    return (
        int((row_sums * row_idx).sum().item()),
        int((col_sums * col_idx).sum().item()),
    )


def is_v4_weight(w: torch.Tensor | None) -> bool:
    """Return True iff ``w`` was packed in-place into IXMM V4 1 KiB SME layout."""
    if w is None or w.ndim != 3 or w.dtype != torch.int8:
        return False
    entry = _V4_WEIGHT_REGISTRY.get(w.data_ptr())
    return entry is not None and entry[0]() is w


def get_v4_weight_scale(w: torch.Tensor) -> torch.Tensor:
    return _V4_WEIGHT_REGISTRY[w.data_ptr()][1]


def update_v4_weight_scale(w: torch.Tensor, scale: torch.Tensor) -> None:
    """Update the scale associated with an already V4-packed weight."""
    ptr = w.data_ptr()
    entry = _V4_WEIGHT_REGISTRY.get(ptr)
    if entry is not None and entry[0]() is w:
        _V4_WEIGHT_REGISTRY[ptr] = (entry[0], scale, entry[2], entry[3])


def invalidate_v4_weight(w: torch.Tensor) -> None:
    """Remove ``w`` from the V4 registry before re-packing overwritten NN bytes."""
    ptr = w.data_ptr()
    entry = _V4_WEIGHT_REGISTRY.get(ptr)
    if entry is not None and entry[0]() is w:
        _V4_WEIGHT_REGISTRY.pop(ptr, None)


def is_v4_weight_stale(w: torch.Tensor) -> bool:
    """Return True if a V4-registered weight was overwritten in-place."""
    entry = _V4_WEIGHT_REGISTRY.get(w.data_ptr())
    if entry is None or entry[0]() is not w:
        return True
    if w._version != entry[2]:
        return True
    return _v4_weight_fingerprint(w) != entry[3]


def _nn_to_logical(w_nn: torch.Tensor) -> torch.Tensor:
    """Invert ``ixmm.gemm.i4_i8_fp16.preswizzle_w4a8_weight(panel_n=0)``."""
    e, k, n2 = w_nn.shape
    n = n2 * 2
    u = w_nn.view(torch.uint8)
    lo = ((u & 0x0F).to(torch.int8) << 4) >> 4
    hi = u.to(torch.int8) >> 4
    sw = torch.stack((lo, hi), dim=-1).reshape(e, k, n)
    x = sw.reshape(e, k // 32, 2, 16, n // 32, 16, 2).transpose(-2, -1).contiguous()
    out = x.clone()
    out[:, :, 0, :, :, 1, :] = x[:, :, 1, :, :, 0, :]
    out[:, :, 1, :, :, 0, :] = x[:, :, 0, :, :, 1, :]
    return out.reshape(e, k, n).contiguous()


def _v4_to_logical(w_v4: torch.Tensor) -> torch.Tensor:
    """Invert ``ixmm.gemm.i4_i8_fp16.pack_w4a8_tiled_weight``."""
    e, k, n2 = w_v4.shape
    n = n2 * 2
    u = w_v4.view(torch.uint8).reshape(e, k // 32, n // 64, 4, 4, 16, 4)
    lo = ((u & 0x0F).to(torch.int8) << 4) >> 4
    hi = u.to(torch.int8) >> 4
    lo = lo.permute(0, 1, 4, 6, 2, 3, 5)
    hi = hi.permute(0, 1, 4, 6, 2, 3, 5)
    return torch.stack((lo, hi), dim=2).reshape(e, k, n).contiguous()


@torch.no_grad()
def v4_to_nn(w_v4: torch.Tensor, *, chunk: int = 4) -> torch.Tensor:
    """Convert V4 1 KiB SME-tiled ``[E, K, N/2]`` int8 back to canonical NN layout."""
    e, k, n2 = w_v4.shape
    n = n2 * 2
    out = torch.empty_like(w_v4)
    for i in range(0, e, chunk):
        sl = w_v4[i : i + chunk]
        ce = sl.shape[0]
        w_log = _v4_to_logical(sl)
        x = w_log.reshape(ce, k // 32, 2, 16, n // 32, 2, 16).clone()
        tr = x[:, :, 0, :, :, 1, :].clone()
        x[:, :, 0, :, :, 1, :] = x[:, :, 1, :, :, 0, :]
        x[:, :, 1, :, :, 0, :] = tr
        x = x.reshape(ce, k, n // 32, 2, 16).transpose(-2, -1).reshape(ce, k, n2, 2)
        lo = x[..., 0].to(torch.uint8) & 0x0F
        hi = x[..., 1].to(torch.uint8) & 0x0F
        out[i : i + chunk].copy_((lo | (hi << 4)).view(torch.int8))
    return out


@torch.no_grad()
def pack_w13_v4_inplace(
    w: torch.Tensor, scale: torch.Tensor, *, chunk: int = 4
) -> bool:
    """Convert canonical NN ``[E, K, N/2]`` int8 to V4 layout in-place (idempotent)."""
    v4_ops = _load_ixmm_v4_ops()
    if v4_ops is None:
        return False
    _, pack_op = v4_ops
    if (
        not w.is_cuda
        or not w.is_contiguous()
        or w.ndim != 3
        or w.dtype != torch.int8
        or not (0 < w.shape[0] <= _V4_MAX_EXPERTS)
        or not (_V4_MIN_K <= w.shape[1] <= _V4_MAX_K)
        or w.shape[1] % 64 != 0
        or w.shape[2] <= 0
        or (w.shape[2] * 2) % 256 != 0
        or w.shape[1] * w.shape[2] > _UINT32_MAX
    ):
        return False
    ptr = w.data_ptr()
    if is_v4_weight(w):
        update_v4_weight_scale(w, scale)
        return True
    for i in range(0, w.shape[0], chunk):
        w[i : i + chunk].copy_(pack_op(_nn_to_logical(w[i : i + chunk])))
    _V4_WEIGHT_REGISTRY[ptr] = (
        weakref.ref(w),
        scale,
        w._version,
        _v4_weight_fingerprint(w),
    )
    return True


def v4_fc1(
    x: torch.Tensor,
    w: torch.Tensor,
    scale_x: torch.Tensor,
    scale_w: torch.Tensor,
    group_layout: torch.Tensor,
    out: torch.Tensor,
) -> torch.Tensor:
    v4_ops = _load_ixmm_v4_ops()
    assert v4_ops is not None, "IXMM V4 FC1 op unavailable for V4-packed weight"
    v4_gemm, _ = v4_ops
    v4_gemm(x, w, scale_x, scale_w, group_layout, out)
    return out


def eager_v4_fc1(
    weights: MoEWeights,
    x: torch.Tensor,
    scale: torch.Tensor,
    device_counts: torch.Tensor,
    dtype: torch.dtype,
) -> torch.Tensor:
    """Run eager/mixed FC1 directly on V4-packed W13 weights without unpacking."""
    weight = weights.w13_weight
    w_scale = get_v4_weight_scale(weight)
    out_n = int(w_scale.shape[-1])
    end = torch.cumsum(device_counts, dim=0, dtype=torch.int32)
    layout = torch.stack((end - device_counts, end), dim=1).to(torch.int32)
    out = torch.empty((x.shape[0], out_n), device=x.device, dtype=dtype)
    return v4_fc1(x, weight, scale.reshape(-1).contiguous(), w_scale, layout, out)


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
    ixmm_swiglu = _load_ixmm_swiglu_quant()
    allowed_widths = (
        _IXMM_GROUPED_SWIGLU_WIDTHS
        if ixmm_swiglu is not None
        else _IXFORMER_GROUPED_SWIGLU_WIDTHS
    )
    if cfg.intermediate not in allowed_widths:
        return (
            "grouped swiglu_quant requires intermediate in "
            f"{allowed_widths}, got {cfg.intermediate}"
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
    if ixmm_swiglu is not None:
        backend._ixmm_swiglu_quant = ixmm_swiglu
    else:
        backend._ixmm_swiglu_quant = None
        try:
            params = inspect.signature(ops.moe_group_gemm_swiglu_quant).parameters
        except (AttributeError, TypeError, ValueError) as exc:
            return f"ixformer.moe_group_gemm_swiglu_quant unavailable or uninspectable ({exc})"
        if "group_layout" not in params or "backend" not in params:
            return "ixformer.moe_group_gemm_swiglu_quant lacks 3-column group_layout support"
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
    routes_in: torch.Tensor | None = None,
    routes_out: torch.Tensor | None = None,
    perm_scratch: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    if is_v4_weight(weights.w13_weight):
        logger.info_once("IXMM W4A8 FC1 active: v4")
        v4_fc1(
            x,
            weights.w13_weight,
            scale_x,
            weights.w13_weight_scale,
            group_layout,
            fc1_out,
        )
    elif can_use_v5_fc1(weights.w13_weight, fc1_out.dtype):
        logger.info_once(
            "IXMM W4A8 FC1 active: v5 (canonical NN, shape=%s)",
            tuple(weights.w13_weight.shape),
        )
        v5_fc1(
            x,
            weights.w13_weight,
            scale_x,
            weights.w13_weight_scale,
            group_layout,
            fc1_out,
        )
    else:
        fc1_gemm = getattr(backend, "_ixmm_fc1_gemm", None)
        if fc1_gemm is None:
            fc1_gemm = _load_ixmm_graph_group_gemm()
            backend._ixmm_fc1_gemm = fc1_gemm
        fc1_gemm(
            x,
            weights.w13_weight,
            scale_x,
            weights.w13_weight_scale,
            group_layout,
            fc1_out,
            backend="cpp",
        )
    if routes_in is not None and routes_out is not None and perm_scratch is not None:
        import ixformer._C as _ixf_c

        limit = -1.0 if backend.limit is None else float(backend.limit)
        _ixf_c.infer.moe_group_gemm_swiglu_quant_sort_routes(
            act_out,
            act_scale_out,
            routes_out,
            perm_scratch,
            fc1_out,
            group_layout,
            routes_in,
            limit,
        )
        return act_out, act_scale_out
    ixmm_swiglu = getattr(backend, "_ixmm_swiglu_quant", False)
    if ixmm_swiglu is False:
        ixmm_swiglu = _load_ixmm_swiglu_quant()
        backend._ixmm_swiglu_quant = ixmm_swiglu
    if (
        ixmm_swiglu is not None
        and group_layout.ndim == 2
        and group_layout.shape[1] in (2, 3)
    ):
        ixmm_swiglu(
            fc1_out,
            group_layout,
            act_out,
            act_scale_out,
            0,
            -1.0 if backend.limit is None else float(backend.limit),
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

    @property
    def supports_packed_int8_decode(self) -> bool:
        """Accept pre-quantized packed INT8 decode packets on ivcore11 NN."""
        return (
            self.selection.arch == "ivcore11"
            and self.selection.layout == "NN"
            and self.config.w13_k == self.hidden
        )

    def gemm(self, weights, x, scale, prefix, layout, output=None, mode=None):
        weight = getattr(weights, prefix + "_weight")
        if prefix == "w13" and is_v4_weight(weight):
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
            weight=weight,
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
        index_fn = (
            ops.moe_compute_token_index_ep_packed_for_decode
            if (
                self.selection.arch == "ivcore11"
                and expert_map is not None
                and 0 < x.shape[0] <= DECODE_INDEX_MAX_TOKENS
            )
            else ops.moe_compute_token_index_ep_packed
        )
        inverse, _, routing_weights, offsets, _, valid = index_fn(
            topk_ids=topk_ids.to(torch.int32),
            num_experts=self.global_num_experts,
            start_expert_id=start,
            end_expert_id=end,
            topk_weights=topk_weights,
            graph_safe=True,
            group_layout=layout,
            packed_to_expert_row=mapping,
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
        routes_in: torch.Tensor | None = None,
        routes_out: torch.Tensor | None = None,
        perm_scratch: torch.Tensor | None = None,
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
            routes_in=routes_in,
            routes_out=routes_out,
            perm_scratch=perm_scratch,
        )
