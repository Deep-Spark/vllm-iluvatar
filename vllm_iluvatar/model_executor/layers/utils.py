# SPDX-License-Identifier: Apache-2.0
"""Iluvatar overrides for ``vllm.model_executor.layers.utils``."""

from __future__ import annotations

import logging
import sys
import weakref
from collections.abc import Iterable
from dataclasses import dataclass

import ixformer.inference.functions as ixf_ops
import torch
from vllm.utils.torch_utils import direct_register_custom_op, vllm_lib

from vllm_iluvatar import envs as ilu_envs
from vllm_iluvatar.model_executor.layers.fp8_backend_policy import (
    FP8_GEMM_OP,
    FP8_GEMV_OP,
    FP8_QUANT_OP,
    selected_native_backend,
)

logger = logging.getLogger(__name__)
_LOGGED_LINEAR_FP8_GEMM = False
_LOGGED_LINEAR_FP8_GEMV = False

# The storage key also identifies tied weights presented through separate
# Tensor objects. Include the view and device so unrelated tensors cannot match.
_WeightStorageKey = tuple[
    torch.device, int, tuple[int, ...], tuple[int, ...], torch.dtype
]


@dataclass
class _FP8WeightEntry:
    source: weakref.ReferenceType[torch.Tensor]
    storage: _WeightStorageKey
    version: int
    fp8: torch.Tensor
    scale: torch.Tensor
    captured: bool = False

    @torch.inference_mode()
    def refresh(self, weight: torch.Tensor, version: int) -> None:
        _quant_weight_per_channel(weight, fp8=self.fp8, scale=self.scale)
        self.version = version


# Eager and compiled dispatch share the cached buffers. Keep buffers used by a
# graph alive as long as the source parameter, which already has to outlive it.
_COMPILED_FP8_WEIGHT_CACHE: dict[int, _FP8WeightEntry] = {}


def process_unquantized_weights_after_loading(
    self: object,
    layer: torch.nn.Module,
) -> None:
    from vllm.model_executor.parameter import ModelWeightParameter

    # Missing stages can forward weight lookup to a module they do not own.
    # Only convert checkpoint parameters registered directly on this layer.
    weight = layer._parameters.get("weight")
    if not isinstance(weight, ModelWeightParameter):
        _clear_single_fp8_weight_cache(layer)
        return

    _clear_single_fp8_weight_cache(layer)
    new_weight = torch.nn.Parameter(
        weight.as_subclass(torch.Tensor),
        requires_grad=weight.requires_grad,
    )
    new_weight.__dict__.update(getattr(weight, "__dict__", {}))
    layer.register_parameter("weight", new_weight)
    _clear_single_fp8_weight_cache(layer)


def _clear_layer_fp8_attributes(layer: object) -> None:
    attrs = getattr(layer, "__dict__", None)
    if isinstance(attrs, dict):
        attrs.pop("_ilu_fp8_w", None)
        attrs.pop("_ilu_fp8_ws", None)


def _invalidate_fp8_weights(layers: Iterable[object]) -> None:
    storage_keys = set()
    for layer in layers:
        _clear_layer_fp8_attributes(layer)
        weight = getattr(layer, "weight", None)
        if _COMPILED_FP8_WEIGHT_CACHE and _weight_eligible_for_fp8(weight):
            storage_keys.add(_weight_storage_key(weight))
    if not storage_keys:
        return

    for wid, entry in list(_COMPILED_FP8_WEIGHT_CACHE.items()):
        if entry.storage not in storage_keys:
            continue
        weight = entry.source()
        if (
            entry.captured
            and weight is not None
            and _weight_storage_key(weight) == entry.storage
        ):
            # Replay bypasses Python and reads the original addresses.
            entry.refresh(weight, _weight_version(weight))
        elif not entry.captured:
            _COMPILED_FP8_WEIGHT_CACHE.pop(wid, None)


def _clear_single_fp8_weight_cache(layer: object) -> None:
    _invalidate_fp8_weights((layer,))


def invalidate_fp8_weight_cache(module: torch.nn.Module) -> None:
    """Refresh graph-bound weights in place and drop other cached weights."""
    modules_fn = getattr(module, "modules", None)
    layers = list(modules_fn()) if callable(modules_fn) else [module]
    tied_heads = [
        tied for layer in layers for tied in getattr(layer, "_ilu_tied_lm_heads", ())
    ]
    _invalidate_fp8_weights((*layers, *tied_heads))


def refresh_preserved_fp8_weights(weights: Iterable[torch.Tensor]) -> bool:
    """Rebuild existing copies of weights restored by level-2 sleep."""
    if not _COMPILED_FP8_WEIGHT_CACHE:
        return False
    keys = {
        _weight_storage_key(weight)
        for weight in weights
        if _weight_eligible_for_fp8(weight)
    }
    refreshed = False
    for entry in list(_COMPILED_FP8_WEIGHT_CACHE.values()):
        if entry.storage not in keys:
            continue
        weight = entry.source()
        if weight is not None and _weight_storage_key(weight) == entry.storage:
            # Remapping kept the pointers but discarded the FP8 values. Reuse
            # the existing buffers, including those referenced by CUDA graphs.
            entry.refresh(weight, _weight_version(weight))
            refreshed = True
    return refreshed


def _linear_fp8_enabled() -> bool:
    return ilu_envs.VLLM_ILU_LINEAR_FP8


def _linear_fp8_gemm_min_m() -> int:
    return ilu_envs.VLLM_ILU_LINEAR_FP8_GEMM_MIN_M


def _has_native_fp8_gemm_backends() -> bool:
    return selected_native_backend(FP8_QUANT_OP) and selected_native_backend(
        FP8_GEMM_OP
    )


def _has_native_fp8_gemv_backend() -> bool:
    return selected_native_backend(FP8_QUANT_OP) and selected_native_backend(
        FP8_GEMV_OP
    )


def _weight_eligible_for_fp8(weight: object) -> bool:
    """Check weights for the FP8 path, whose projection output is BF16."""
    if not isinstance(weight, torch.Tensor) or weight.ndim != 2:
        return False
    if not weight.is_cuda or weight.dtype != torch.bfloat16:
        return False
    n, k = weight.shape
    return n > 0 and k >= 64 and k % 64 == 0


def _fp8_aligned_matrix(value: torch.Tensor) -> torch.Tensor:
    """Keep aligned, padded rows and copy layouts the native FP8 kernels reject."""
    if (
        value.stride(-1) == 1
        and value.shape[-1] <= value.stride(0) <= 2**31 - 1
        and value.stride(0) % 8 == 0
        and value.data_ptr() % 16 == 0
    ):
        return value
    # An offset view may already be contiguous but still have an unaligned pointer.
    return value.clone(memory_format=torch.contiguous_format)


def _fp8_bias(bias: torch.Tensor | None) -> torch.Tensor | None:
    if bias is None:
        return None
    bias = bias.to(torch.bfloat16)
    if not bias.is_contiguous() or bias.data_ptr() % 4:
        bias = bias.clone(memory_format=torch.contiguous_format)
    return bias


def _quant_weight_per_channel(
    weight: torch.Tensor,
    *,
    fp8: torch.Tensor | None = None,
    scale: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """BF16 weight [N,K] -> FP8 e4m3 + per-row (output-channel) scale [N]."""
    weight = _fp8_aligned_matrix(weight.detach())
    if fp8 is None and scale is None:
        return ixf_ops.fp8_per_token_dynamic_scaled(weight)
    return ixf_ops.fp8_per_token_dynamic_scaled(
        weight, fp8_output=fp8, output_scales=scale
    )


def _weight_storage_key(weight: torch.Tensor) -> _WeightStorageKey:
    return (
        weight.device,
        weight.data_ptr(),
        tuple(weight.shape),
        weight.stride(),
        weight.dtype,
    )


def _weight_version(weight: torch.Tensor) -> int:
    return -1 if weight.is_inference() else weight._version


def _store_fp8_weight(
    weight: torch.Tensor,
    storage: _WeightStorageKey,
    version: int,
    fp8: torch.Tensor,
    scale: torch.Tensor,
) -> None:
    wid = id(weight)

    def _evict_dead_ref(dead_ref: weakref.ReferenceType[torch.Tensor]) -> None:
        entry = _COMPILED_FP8_WEIGHT_CACHE.get(wid)
        if entry is not None and entry.source is dead_ref:
            _COMPILED_FP8_WEIGHT_CACHE.pop(wid, None)

    source = weakref.ref(weight, _evict_dead_ref)
    _COMPILED_FP8_WEIGHT_CACHE[wid] = _FP8WeightEntry(
        source, storage, version, fp8, scale
    )


def _get_or_create_fp8_weight_for_tensor(
    weight: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    storage = _weight_storage_key(weight)
    version = _weight_version(weight)
    entry = _COMPILED_FP8_WEIGHT_CACHE.get(id(weight))
    capturing = torch.cuda.is_current_stream_capturing()
    if entry is not None and entry.source() is weight and entry.storage == storage:
        if entry.version == version:
            entry.captured |= capturing
            return entry.fp8, entry.scale
        if entry.captured and not capturing:
            entry.refresh(weight, version)
            return entry.fp8, entry.scale

    fp8, scale = _quant_weight_per_channel(weight)
    # A cold capture quantizes from the live weight on every replay. Its
    # graph-pool allocations cannot be reused by eager code or another graph.
    if not capturing:
        _store_fp8_weight(weight, storage, version, fp8, scale)
    return fp8, scale


def _get_or_create_fp8_weight(
    layer: torch.nn.Module,
    weight: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Get the shared FP8 weight and expose persistent buffers on the layer."""
    fp8, scale = _get_or_create_fp8_weight_for_tensor(weight)
    entry = _COMPILED_FP8_WEIGHT_CACHE.get(id(weight))
    if entry is not None and entry.fp8 is fp8:
        layer._ilu_fp8_w = fp8
        layer._ilu_fp8_ws = scale
    return fp8, scale


def _gemv_shape_and_dtype_ok(x: torch.Tensor, weight: torch.Tensor, m: int) -> bool:
    if x.dtype != torch.bfloat16:
        return False
    n, k = weight.shape
    return 1 <= m <= 5 and n > 0 and n % 32 == 0 and 64 <= k <= 8192 and k % 64 == 0


def _can_use_linear_fp8_gemv(x: object, weight: object) -> bool:
    """Check whether ``1 <= M <= 5`` BF16 input/weight fits fused FP8 GEMV."""
    if not _linear_fp8_enabled():
        return False
    if not isinstance(x, torch.Tensor) or not _weight_eligible_for_fp8(weight):
        return False
    if not x.is_cuda:
        return False
    if x.ndim < 1 or weight.ndim != 2 or x.shape[-1] != weight.shape[1]:
        return False
    m = x.numel() // weight.shape[1]
    if not _gemv_shape_and_dtype_ok(x, weight, m):
        return False
    return _has_native_fp8_gemv_backend()


def _run_fp8_gemv_2d(
    x2d: torch.Tensor,
    w_fp8: torch.Tensor,
    w_scale: torch.Tensor,
    bias: torch.Tensor | None,
) -> torch.Tensor:
    x2d = _fp8_aligned_matrix(x2d)
    out = torch.empty(
        (x2d.shape[0], w_fp8.shape[0]),
        dtype=torch.bfloat16,
        device=x2d.device,
    )
    ixf_ops.per_channel_gemv_bf16_fp8_bf16(
        x2d,
        w_fp8,
        w_scale,
        out,
        _fp8_bias(bias),
    )
    global _LOGGED_LINEAR_FP8_GEMV
    if not _LOGGED_LINEAR_FP8_GEMV:
        _LOGGED_LINEAR_FP8_GEMV = True
        logger.info(
            "ILU: linear fused FP8 GEMV M=%d K=%d N=%d",
            x2d.shape[0],
            x2d.shape[1],
            w_fp8.shape[0],
        )
    return out


def _linear_fp8_gemv(
    layer: torch.nn.Module,
    x: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor | None,
) -> torch.Tensor:
    orig_shape = x.shape
    x2d = x.reshape(-1, x.shape[-1])
    w_fp8, w_scale = _get_or_create_fp8_weight(layer, weight)
    out = _run_fp8_gemv_2d(x2d, w_fp8, w_scale, bias)
    return out.view(*orig_shape[:-1], weight.shape[0])


def _can_use_linear_fp8_gemm(x: object, weight: object) -> bool:
    """Check whether ``M > min_m`` input/weight fits dynamic-act FP8 GEMM."""
    if not _linear_fp8_enabled():
        return False
    if not isinstance(x, torch.Tensor) or not _weight_eligible_for_fp8(weight):
        return False
    if not x.is_cuda or x.dtype != torch.bfloat16:
        return False
    if x.ndim < 1 or x.shape[-1] != weight.shape[1]:
        return False
    k = x.shape[-1]
    m = x.numel() // k
    if m <= _linear_fp8_gemm_min_m():
        return False
    return _has_native_fp8_gemm_backends()


def _run_fp8_gemm_2d(
    x2d: torch.Tensor,
    w_fp8: torch.Tensor,
    w_scale: torch.Tensor,
    bias: torch.Tensor | None,
    *,
    log_linear: bool = True,
) -> torch.Tensor:
    x2d = _fp8_aligned_matrix(x2d)
    if log_linear:
        global _LOGGED_LINEAR_FP8_GEMM
        if not _LOGGED_LINEAR_FP8_GEMM:
            _LOGGED_LINEAR_FP8_GEMM = True
            logger.info(
                "ILU: linear FP8 GEMM M=%d K=%d N=%d",
                x2d.shape[0],
                x2d.shape[1],
                w_fp8.shape[0],
            )
    a_fp8, a_scale = ixf_ops.fp8_per_token_dynamic_scaled(x2d)
    return ixf_ops.fp8_per_channel_mm(
        a_fp8,
        w_fp8,
        a_scale,
        w_scale,
        bias=_fp8_bias(bias),
    )


def _linear_fp8_gemm(
    layer: torch.nn.Module,
    x: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor | None,
) -> torch.Tensor:
    """Dynamic per-token act quant + cached per-channel weight FP8 GEMM."""
    orig_shape = x.shape
    x2d = x.reshape(-1, x.shape[-1])
    w_fp8, w_scale = _get_or_create_fp8_weight(layer, weight)
    out = _run_fp8_gemm_2d(x2d, w_fp8, w_scale, bias, log_linear=True)
    return out.view(*orig_shape[:-1], weight.shape[0])


def _ilu_linear_fp8_dispatch_impl(
    x2d: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor | None,
    min_m: int,
    allow_gemv: bool,
) -> torch.Tensor:
    # The FP8 GEMM writes BF16 and can overflow when cast back to FP16.
    if x2d.dtype != torch.bfloat16 or weight.dtype != torch.bfloat16:
        return ixf_ops.linear(x2d, weight, bias)
    m = x2d.shape[0]
    if (
        allow_gemv
        and _gemv_shape_and_dtype_ok(x2d, weight, m)
        and _has_native_fp8_gemv_backend()
    ):
        w_fp8, w_scale = _get_or_create_fp8_weight_for_tensor(weight)
        return _run_fp8_gemv_2d(x2d, w_fp8, w_scale, bias)
    if m > min_m and _has_native_fp8_gemm_backends():
        w_fp8, w_scale = _get_or_create_fp8_weight_for_tensor(weight)
        return _run_fp8_gemm_2d(x2d, w_fp8, w_scale, bias, log_linear=allow_gemv)
    return ixf_ops.linear(x2d, weight, bias)


def _ilu_linear_fp8_dispatch_fake(
    x2d: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor | None,
    min_m: int,
    allow_gemv: bool,
) -> torch.Tensor:
    return x2d.new_empty((x2d.shape[0], weight.shape[0]))


def _ilu_linear_fp8_dispatch_entry(
    x2d: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor | None,
    min_m: int,
    allow_gemv: bool,
) -> torch.Tensor:
    mod = sys.modules.get(__name__)
    fn = getattr(mod, "_ilu_linear_fp8_dispatch_impl", _ilu_linear_fp8_dispatch_impl)
    return fn(x2d, weight, bias, min_m, allow_gemv)


def _ensure_ilu_linear_fp8_custom_op() -> None:
    if hasattr(torch.ops.vllm, "ilu_linear_fp8_dispatch"):
        return
    direct_register_custom_op(
        op_name="ilu_linear_fp8_dispatch",
        op_func=_ilu_linear_fp8_dispatch_entry,
        mutates_args=[],
        fake_impl=_ilu_linear_fp8_dispatch_fake,
    )
    vllm_lib.impl(
        "ilu_linear_fp8_dispatch",
        torch.library.fallthrough_kernel,
        dispatch_key="Autograd",
    )


_ensure_ilu_linear_fp8_custom_op()


def _can_compile_linear_fp8(x: object, weight: object) -> bool:
    if not _linear_fp8_enabled():
        return False
    if not isinstance(x, torch.Tensor) or not _weight_eligible_for_fp8(weight):
        return False
    if not x.is_cuda or x.dtype != torch.bfloat16:
        return False
    if x.ndim < 1 or x.shape[-1] != weight.shape[1]:
        return False
    return _has_native_fp8_gemv_backend() or _has_native_fp8_gemm_backends()


def default_unquantized_gemm(
    layer: torch.nn.Module,
    x: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor | None = None,
):
    if (
        bias is None
        and x.dtype in (torch.half, torch.bfloat16)
        and weight.dtype == torch.float32
    ):
        w_fp32 = getattr(layer, "weight", weight)
        if torch.compiler.is_compiling():
            return torch.nn.functional.linear(x.to(w_fp32.dtype), w_fp32)
        return ixf_ops.mixed_type_linear(input=x, weight=w_fp32)
    if x.dtype == torch.float32:
        return torch.nn.functional.linear(x, weight, bias)
    if torch.compiler.is_compiling():
        if _can_compile_linear_fp8(x, weight):
            out2d = torch.ops.vllm.ilu_linear_fp8_dispatch(
                x.reshape(-1, x.shape[-1]),
                weight,
                bias,
                _linear_fp8_gemm_min_m(),
                True,
            )
            return out2d.view(*x.shape[:-1], weight.shape[0])
        if ilu_envs.ixformer_torch_ops_enabled():
            return ixf_ops.linear(x, weight, bias)
        return torch.nn.functional.linear(x, weight, bias)

    if _linear_fp8_enabled():
        if _can_use_linear_fp8_gemv(x, weight):
            return _linear_fp8_gemv(layer, x, weight, bias)
        if _can_use_linear_fp8_gemm(x, weight):
            return _linear_fp8_gemm(layer, x, weight, bias)

    return ixf_ops.linear(x, weight, bias)
