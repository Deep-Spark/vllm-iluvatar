# SPDX-License-Identifier: Apache-2.0
"""Iluvatar overrides for ``vllm.model_executor.layers.utils``."""

from __future__ import annotations

import logging
import sys
import weakref

import ixformer.inference.functions as ixf_ops
import torch
from vllm.utils.torch_utils import direct_register_custom_op, vllm_lib

from vllm_iluvatar import envs as ilu_envs

logger = logging.getLogger(__name__)
_LOGGED_LINEAR_FP8_GEMM = False
_LOGGED_LINEAR_FP8_GEMV = False

# Keyed by id(weight) -> (weakref(weight), (data_ptr, ver, shape, dtype), w_fp8, w_scale)
# Shared between eager ``layer._ilu_fp8_w`` and compiled custom-op execution so
# ``torch.compile`` never mutates ``nn.Module`` attributes during tracing and
# never allocates a duplicate FP8 weight buffer.
_COMPILED_FP8_WEIGHT_CACHE: dict[
    int,
    tuple[
        weakref.ReferenceType[torch.Tensor],
        tuple[int, int, tuple[int, ...], torch.dtype],
        torch.Tensor,
        torch.Tensor,
    ],
] = {}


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


def _evict_compiled_fp8_weight(weight: object) -> None:
    if not isinstance(weight, torch.Tensor):
        return
    _COMPILED_FP8_WEIGHT_CACHE.pop(id(weight), None)
    ptr = weight.data_ptr()
    stale_ids = [
        wid
        for wid, entry in list(_COMPILED_FP8_WEIGHT_CACHE.items())
        if entry[1][0] == ptr
    ]
    for wid in stale_ids:
        _COMPILED_FP8_WEIGHT_CACHE.pop(wid, None)


def _clear_single_fp8_weight_cache(layer: object) -> None:
    _evict_compiled_fp8_weight(getattr(layer, "weight", None))
    d = getattr(layer, "__dict__", None)
    if isinstance(d, dict):
        d.pop("_ilu_fp8_w", None)
        d.pop("_ilu_fp8_ws", None)
        d.pop("_ilu_fp8_w_key", None)


def invalidate_fp8_weight_cache(module: torch.nn.Module) -> None:
    """Drop cached per-channel FP8 weights on ``module`` and its submodules."""
    modules_fn = getattr(module, "modules", None)
    targets = modules_fn() if callable(modules_fn) else (module,)
    for sub in targets:
        _clear_single_fp8_weight_cache(sub)
        for tied in tuple(getattr(sub, "_ilu_tied_lm_heads", ())):
            _clear_single_fp8_weight_cache(tied)


def _linear_fp8_enabled() -> bool:
    return ilu_envs.VLLM_ILU_LINEAR_FP8


def _linear_fp8_gemm_min_m() -> int:
    return ilu_envs.VLLM_ILU_LINEAR_FP8_GEMM_MIN_M


def _ixformer_uses_torch_ops() -> bool:
    try:
        from ixformer.core import config as ixf_config

        return bool(ixf_config.IXFORMER_USE_TORCH_OPS)
    except Exception:
        return False


def _has_native_ixformer_backend(op_name: str) -> bool:
    """Return True iff ixformer exposes a non-reference backend on this arch."""
    try:
        from ixformer.inference.backend_registry import registry

        backends = registry.available_backends(op_name)
    except Exception:
        return False
    return any(b != "torch" for b in backends)


def _has_native_fp8_gemm_backends() -> bool:
    return _has_native_ixformer_backend(
        "fp8_per_token_dynamic_scaled"
    ) and _has_native_ixformer_backend("fp8_per_channel_mm")


def _has_native_fp8_gemv_backend() -> bool:
    return _has_native_ixformer_backend(
        "fp8_per_token_dynamic_scaled"
    ) and _has_native_ixformer_backend("per_channel_gemv_bf16_fp8_bf16")


def _weight_eligible_for_fp8(weight: object) -> bool:
    """Shared dtype/device/alignment check for FP8 weight quantization & GEMM."""
    if not isinstance(weight, torch.Tensor) or weight.ndim != 2:
        return False
    if not weight.is_cuda or weight.dtype not in (torch.float16, torch.bfloat16):
        return False
    n, k = weight.shape
    return n > 0 and k >= 64 and k % 64 == 0


def _quant_weight_per_channel(
    weight: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """BF16/FP16 weight [N,K] -> FP8 e4m3 + per-row (output-channel) scale [N]."""
    w = weight.detach()
    if not w.is_contiguous():
        w = w.contiguous()
    return ixf_ops.fp8_per_token_dynamic_scaled(w)


def _weight_cache_meta_key(
    weight: torch.Tensor,
) -> tuple[int, int, tuple[int, ...], torch.dtype]:
    ver = -1 if weight.is_inference() else weight._version
    return (weight.data_ptr(), ver, tuple(weight.shape), weight.dtype)


def _store_compiled_fp8_weight(
    weight: torch.Tensor,
    meta_key: tuple[int, int, tuple[int, ...], torch.dtype],
    w_fp8: torch.Tensor,
    w_scale: torch.Tensor,
) -> None:
    wid = id(weight)

    def _evict_dead_ref(
        dead_ref: weakref.ReferenceType[torch.Tensor],
        k: int = wid,
    ) -> None:
        cur = _COMPILED_FP8_WEIGHT_CACHE.get(k)
        if cur is not None and cur[0] is dead_ref:
            _COMPILED_FP8_WEIGHT_CACHE.pop(k, None)

    ref = weakref.ref(weight, _evict_dead_ref)
    _COMPILED_FP8_WEIGHT_CACHE[wid] = (ref, meta_key, w_fp8, w_scale)


def _get_or_create_fp8_weight_for_tensor(
    weight: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    meta_key = _weight_cache_meta_key(weight)
    entry = _COMPILED_FP8_WEIGHT_CACHE.get(id(weight))
    if entry is not None and entry[0]() is weight and entry[1] == meta_key:
        return entry[2], entry[3]
    w_fp8, w_scale = _quant_weight_per_channel(weight)
    _store_compiled_fp8_weight(weight, meta_key, w_fp8, w_scale)
    return w_fp8, w_scale


def _get_or_create_fp8_weight(
    layer: torch.nn.Module,
    weight: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return cached per-channel FP8 weight (rebuilt on reload or copy_)."""
    meta_key = _weight_cache_meta_key(weight)
    key = (meta_key[0], meta_key[1])
    d = getattr(layer, "__dict__", None)
    if isinstance(d, dict):
        w_fp8 = d.get("_ilu_fp8_w")
        w_scale = d.get("_ilu_fp8_ws")
        cached_key = d.get("_ilu_fp8_w_key")
    else:
        w_fp8 = getattr(layer, "_ilu_fp8_w", None)
        w_scale = getattr(layer, "_ilu_fp8_ws", None)
        cached_key = getattr(layer, "_ilu_fp8_w_key", None)
    if w_fp8 is not None and w_scale is not None and cached_key == key:
        _store_compiled_fp8_weight(weight, meta_key, w_fp8, w_scale)
        return w_fp8, w_scale
    w_fp8, w_scale = _get_or_create_fp8_weight_for_tensor(weight)
    layer._ilu_fp8_w = w_fp8
    layer._ilu_fp8_ws = w_scale
    layer._ilu_fp8_w_key = key
    return w_fp8, w_scale


def _gemv_shape_and_dtype_ok(x: torch.Tensor, weight: torch.Tensor, m: int) -> bool:
    if x.dtype != torch.bfloat16 or weight.dtype != torch.bfloat16:
        return False
    n, k = weight.shape
    return 1 <= m <= 5 and n > 0 and n % 32 == 0 and 64 <= k <= 8192 and k % 64 == 0


def _can_use_linear_fp8_gemv(x: object, weight: object) -> bool:
    """Check whether ``1 <= M <= 5`` BF16 input/weight fits fused FP8 GEMV."""
    if not _linear_fp8_enabled():
        return False
    if not isinstance(x, torch.Tensor) or not isinstance(weight, torch.Tensor):
        return False
    if not x.is_cuda or not weight.is_cuda:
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
    if x2d.stride(-1) != 1:
        x2d = x2d.contiguous()
    out = torch.empty(
        (x2d.shape[0], w_fp8.shape[0]),
        dtype=torch.bfloat16,
        device=x2d.device,
    )
    bias_bf16 = None
    if bias is not None:
        bias_bf16 = bias if bias.dtype == torch.bfloat16 else bias.to(torch.bfloat16)
    ixf_ops.per_channel_gemv_bf16_fp8_bf16(
        x2d,
        w_fp8,
        w_scale,
        out,
        bias_bf16,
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
    if not x.is_cuda or x.dtype not in (torch.float16, torch.bfloat16):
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
    if x2d.stride(-1) != 1:
        x2d = x2d.contiguous()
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
    bias_bf16 = None
    if bias is not None:
        bias_bf16 = bias if bias.dtype == torch.bfloat16 else bias.to(torch.bfloat16)
    out = ixf_ops.fp8_per_channel_mm(
        a_fp8,
        w_fp8,
        a_scale,
        w_scale,
        bias=bias_bf16,
    )
    if out.dtype != x2d.dtype:
        out = out.to(x2d.dtype)
    return out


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
    if not x.is_cuda or x.dtype not in (torch.float16, torch.bfloat16):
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
        if _ixformer_uses_torch_ops():
            return ixf_ops.linear(x, weight, bias)
        return torch.nn.functional.linear(x, weight, bias)

    if _linear_fp8_enabled():
        if _can_use_linear_fp8_gemv(x, weight):
            return _linear_fp8_gemv(layer, x, weight, bias)
        if _can_use_linear_fp8_gemm(x, weight):
            return _linear_fp8_gemm(layer, x, weight, bias)

    return ixf_ops.linear(x, weight, bias)
