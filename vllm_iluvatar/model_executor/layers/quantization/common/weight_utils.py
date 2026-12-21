# SPDX-License-Identifier: Apache-2.0
"""Shared helpers used while loading / deriving expert weights.

Dummy bringup (``--load-format dummy``) mirrors upstream ``DummyModelLoader``:
the loader fills random source tensors, then Methods run
``process_weights_after_loading``. Method-level dummy branches are restricted
to three carve-outs only:

1. **Coverage skip** — shard / staging maps DummyModelLoader never fills
   (``dummy_guard`` check half).
2. **Scale sanitize** — random UE8M0/float scales that would fail finite checks
   (``dummy_guard`` sanitize half).
3. **VRAM-sensitive skip-convert** — allocate final contract shapes in
   ``create_weights`` under dummy (NVFP4 MoE, MXFP8 Linear). Dense W8A8 online
   Linear does **not** qualify: run the real ``_quantize`` path like upstream.

Public surface for Methods: ``is_dummy_load``, ``dummy_guard``,
``moe_scale_data``, ``alloc_for_load``, ``neutralize_dummy_params``,
``require_non_streaming_load``. Call sites import the ``weight_utils``
module (not the bare ``is_dummy_load`` name) so tests patch one target.

Everything else (Engram / DFly side tables, FP8 ``fill_`` patch) stays outside
quant Methods.

Load-mode truth source: ``common.load_mode`` (bound at loader ``__init__``).
"""

from __future__ import annotations

from collections.abc import Callable

import torch
from vllm.logger import init_logger

from vllm_iluvatar.model_executor.layers.quantization.common import load_mode

logger = init_logger(__name__)


def is_dummy_load() -> bool:
    """True under ``--load-format dummy`` (see ``load_mode.is_dummy``)."""
    return load_mode.is_dummy()


def alloc_for_load(
    shape,
    dtype: torch.dtype,
    *,
    scale: bool = False,
    device: torch.device | str | None = None,
) -> torch.Tensor:
    """``empty`` on real load; dummy uses zeros + neutral scale.

    Upstream ``initialize_single_dummy_weight`` skips non-floating tensors
    off ROCm, so integer contract weights stay at the ``create_weights``
    init. Dummy therefore allocates zeros and ``127`` / ``1.0`` scales.
    """
    kwargs: dict = {"dtype": dtype}
    if device is not None:
        kwargs["device"] = device
    if is_dummy_load():
        if scale:
            fill = 127 if dtype == torch.uint8 else 1
            return torch.full(shape, fill, **kwargs)
        return torch.zeros(shape, **kwargs)
    return torch.empty(shape, **kwargs)


def mark_dummy_scale_values(model: torch.nn.Module) -> None:
    """Tell DummyModelLoader to keep neutral dummy scales.

    Upstream ``initialize_single_dummy_weight`` overwrites floating tensors
    with ``uniform_(-1e-3, 1e-3)`` unless ``dummy_weight_value`` is set.
    Scale-named params keep ``1.0`` / UE8M0 ``127`` through that fill.
    """
    if not is_dummy_load():
        return
    for module in model.modules():
        tensors = list(module.named_parameters(recurse=False))
        tensors.extend(module.named_buffers(recurse=False))
        for name, tensor in tensors:
            if tensor is None or tensor.is_meta or "scale" not in name:
                continue
            if tensor.dtype == torch.uint8:
                tensor.dummy_weight_value = 127
            elif tensor.is_floating_point():
                tensor.dummy_weight_value = 1.0


def neutralize_dummy_params(layer: torch.nn.Module) -> None:
    """In-place dummy init for every parameter on ``layer``.

    Scale-named tensors get the neutral dummy value (``127`` for UE8M0
    ``uint8``, ``1.0`` for floating) and ``dummy_weight_value`` so the later
    DummyModelLoader fill does not randomize them. Other non-floating tensors
    (int32 qweight / qzeros / i8 scales, packed weights) become zeros. Other
    floating tensors stay for DummyModelLoader to fill.
    """
    if not is_dummy_load():
        return
    for name, param in layer.named_parameters(recurse=False):
        if param is None or param.is_meta:
            continue
        if "scale" in name:
            if param.dtype == torch.uint8:
                param.data.fill_(127)
                param.dummy_weight_value = 127
                continue
            if param.is_floating_point():
                param.data.fill_(1)
                param.dummy_weight_value = 1.0
                continue
        if not param.is_floating_point():
            param.data.zero_()


# Checkpoint loaders that hand a single shard pass (plus dummy, which never
# streams). Explicit ``hf`` / ``mistral`` use DefaultModelLoader like ``auto``.
# ``enable_multithread_load`` reorders file completion and is rejected:
# streaming converters cap half-loaded (expert, shard) staging at
# ``max_pending_shards``. ``fastsafetensors`` uses ParallelLoader and is
# not on this list until shard arrival order is verified.
NON_STREAMING_LOAD_FORMATS = frozenset(
    {
        "auto",
        "safetensors",
        "pt",
        "npcache",
        "dummy",
        "hf",
        "mistral",
    }
)


def _normalized_load_format(raw) -> str:
    return str(getattr(raw, "value", raw)).lower()


def require_non_streaming_load(*, where: str) -> str | None:
    """Return normalized load_format when the loader is in the allow-list.

    Returns ``None`` when no vLLM config is bound (unit tests).
    ``enable_multithread_load`` is rejected: converters assume nearby
    weight/scale (or w1/w3) arrival.
    """
    from vllm.config import get_current_vllm_config_or_none

    cfg = get_current_vllm_config_or_none()
    if cfg is None:
        return None
    fmt = _normalized_load_format(cfg.load_config.load_format)
    if fmt == "fastsafetensors":
        raise ValueError(
            f"{where} does not support load_format='fastsafetensors'; "
            "ParallelLoader shard arrival order is unverified. Use safetensors."
        )
    if fmt not in NON_STREAMING_LOAD_FORMATS:
        raise ValueError(
            f"{where} requires a non-streaming weight loader; "
            f"load_format={fmt!r} may interleave shards. Supported: "
            f"{sorted(NON_STREAMING_LOAD_FORMATS)}"
        )
    extra = cfg.load_config.model_loader_extra_config
    if isinstance(extra, dict) and extra.get("enable_multithread_load"):
        raise ValueError(
            f"{where} does not support enable_multithread_load; "
            "streaming converters need sequential shard arrival"
        )
    return fmt


def sanitize_dummy_scale(tensor: torch.Tensor) -> torch.Tensor:
    """Carve-out (2): in-place make random dummy scales convertible.

    UE8M0 ``uint8``: clamp away reserved NaN byte 255.
    Floating (incl. float8 via fp32 round-trip): finite + clamp to dtype tiny.
    """
    if tensor.dtype == torch.uint8:
        tensor.clamp_(0, 254)
        return tensor
    if not tensor.is_floating_point():
        return tensor
    # float8 has no in-place nan_to_num; round-trip through fp32.
    if torch.finfo(tensor.dtype).bits < 16:
        fixed = tensor.float().nan_to_num(nan=1.0, posinf=1.0, neginf=1.0)
        fixed.clamp_(min=float(torch.finfo(tensor.dtype).tiny))
        tensor.copy_(fixed.to(tensor.dtype))
        return tensor
    tensor.nan_to_num_(nan=1.0, posinf=1.0, neginf=1.0)
    tensor.clamp_(min=float(torch.finfo(tensor.dtype).tiny))
    return tensor


def dummy_guard(
    check: Callable[[], None],
    *scales: torch.Tensor | None,
) -> bool:
    """Carve-outs (1)+(2): skip coverage ``check``; sanitize scales. Return is_dummy.

    Shared MoE finalize: DummyModelLoader never fills shard maps; sanitize
    scales so UE8M0 / finite checks do not trip on random bytes.
    """
    if is_dummy_load():
        for scale in scales:
            if scale is not None:
                sanitize_dummy_scale(scale)
        return True
    check()
    return False


def moe_scale_data(layer: torch.nn.Module) -> tuple[torch.Tensor | None, ...]:
    """``w13`` / ``w2`` scale storages for ``dummy_guard``, or ``None`` if absent."""
    scales = []
    for name in ("w13_weight_scale", "w2_weight_scale"):
        scale = getattr(layer, name, None)
        scales.append(None if scale is None else scale.data)
    if is_dummy_load() and all(scale is None for scale in scales):
        logger.debug(
            "dummy moe_scale_data: %s has neither w13_weight_scale nor "
            "w2_weight_scale; dummy_guard will skip scale sanitize",
            type(layer).__name__,
        )
    return tuple(scales)


def publish_derived_weight(
    layer: torch.nn.Module, name: str, tensor: torch.Tensor
) -> None:
    """Attach a load-time-derived tensor under ``name``, as a buffer.

    Not ``replace_parameter``: the loader calls
    ``process_weights_after_loading`` inside ``device_loading_context``, which
    records every parameter that was on CPU on entry and, on exit, moves
    whatever still carries that *name* back to CPU. Since the ix30 FP4 image is
    published under the checkpoint's own names, keeping it a Parameter means the
    context evicts it to host memory the moment the context closes, and the
    first ``group_gemm_fp4`` then fails with "weight must be on the same CUDA
    device as a".

    A non-persistent buffer is both immune to that (the restore loop walks
    ``named_parameters()``) and the honest description of what this is: a
    derived, kernel-private tensor, not a checkpoint parameter, so it should
    also stay out of ``state_dict()``.
    """
    layer._parameters.pop(name, None)
    layer._buffers.pop(name, None)
    layer.register_buffer(name, tensor, persistent=False)
