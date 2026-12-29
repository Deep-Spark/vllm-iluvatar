# SPDX-License-Identifier: Apache-2.0
"""GLM projection selection and graph-stable derived logit weights."""

from __future__ import annotations

import ixformer.inference.functions as ixf_ops
import torch
from vllm.logger import init_logger

from vllm_iluvatar import envs as ilu_envs
from vllm_iluvatar.model_executor.layers.quantization.common.dense_w4a8 import (
    W4A8_VALID_GROUP_SIZES,
    quantize_w4a8_mse_chunk,
)

from . import config

logger = init_logger(__name__)


def configure_dense_w4a8(decoder: torch.nn.Module) -> None:
    """Absorbed MLA projections are read directly, never through Linear.apply."""
    targets = config.dense_targets()
    if not targets:
        return
    suffixes = tuple("." + t.strip() for t in targets.split(",") if t.strip())
    layout = (config.dense_group(), config.dense_panel())
    for module in decoder.modules():
        prefix = getattr(module, "prefix", None)
        if (
            isinstance(prefix, str)
            and ("." + prefix).endswith(suffixes)
            and not hasattr(module, "bmm_geom")
        ):
            module._ilu_dense_w4a8_config = layout


def _eligible(weight: torch.Tensor | None, alignment: int) -> bool:
    return (
        weight is not None
        and weight.is_cuda
        and weight.ndim == 2
        and min(weight.shape) > 0
        and weight.dtype in (torch.bfloat16, torch.float16)
        and weight.shape[0] % alignment == 0
        and weight.shape[1] % alignment == 0
    )


def supports_w4_head(weight: torch.Tensor | None, group: int) -> bool:
    # ValidateAndLaunchGraphGroup checks the local shard, including for 3-D weights.
    return (
        _eligible(weight, 64)
        and weight.shape[0] % 128 == 0
        and group in W4A8_VALID_GROUP_SIZES
        and (group == 0 or (weight.shape[1] >= 256 and weight.shape[1] % group == 0))
    )


_W4A8_LM_HEAD_MAX_CACHED_M = 4096


def _quantize_head(
    weight: torch.Tensor,
    group_size: int,
    chunk_rows: int = 4096,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Quantize BF16/FP16 ``[N, K]`` head weight to ixmm W4A8 NN layout.

    Quantizes and preswizzles in ``chunk_rows``-wide N slices (multiple of 512)
    on GPU so peak temporary VRAM stays under ~250 MiB instead of expanding the
    entire ``[1, K, N]`` matrix to ``int64`` at once.
    """
    from ixmm.gemm.i4_i8_fp16 import preswizzle_w4a8_weight

    n, k = weight.shape
    device = weight.device
    packed_weight = torch.empty((1, k, n // 2), dtype=torch.int8, device=device)
    effective_gs = group_size if group_size > 0 else k
    num_groups = k // effective_gs
    if group_size > 0:
        scales = torch.empty((n, num_groups), dtype=torch.float32, device=device)
    else:
        scales = torch.empty((n,), dtype=torch.float32, device=device)

    for start in range(0, n, chunk_rows):
        end = min(start + chunk_rows, n)
        chunk = weight[start:end].float()
        q_chunk, scale_chunk = quantize_w4a8_mse_chunk(chunk, group_size)
        scales[start:end] = scale_chunk

        q_kn = q_chunk.transpose(0, 1).unsqueeze(0).contiguous()
        del chunk, q_chunk, scale_chunk
        packed_weight[:, :, start // 2 : end // 2] = preswizzle_w4a8_weight(
            q_kn, panel_n=0
        )
        del q_kn

    if group_size > 0:
        weight_scale = scales.transpose(0, 1).unsqueeze(0).contiguous()
    else:
        weight_scale = scales.unsqueeze(0).contiguous()
    return packed_weight, weight_scale


class _W4A8HeadLinearMethod:
    """CUDA-graph-safe W4A8 INT4xINT8 linear method for the LM head."""

    def __init__(self) -> None:
        from ixmm.gemm.i4_i8_fp16 import gemm_i4_i8_fp16_graph_group_v3

        self._gemm = gemm_i4_i8_fp16_graph_group_v3

    def apply(
        self,
        layer: W4A8HeadProxy,
        x: torch.Tensor,
        bias: torch.Tensor | None = None,
    ) -> torch.Tensor:
        orig_shape = x.shape[:-1]
        k = x.shape[-1]
        n = layer.output_size_per_partition
        x_2d = x.reshape(-1, k).contiguous()
        m = x_2d.shape[0]
        if m == 0:
            return torch.empty((*orig_shape, n), dtype=x.dtype, device=x.device)

        x_q, x_s = ixf_ops.scaled_int8_quant(x_2d)
        x_s = x_s.reshape(-1)
        if m < layer._group_layout_table.shape[0]:
            group_layout = layer._group_layout_table[m : m + 1]
        else:
            group_layout = torch.tensor([[0, m]], dtype=torch.int32, device=x.device)

        out = torch.empty((m, n), dtype=x.dtype, device=x.device)
        bias_2d = bias.unsqueeze(0) if (bias is not None and bias.ndim == 1) else bias
        self._gemm(
            x_q,
            layer.weight,
            x_s,
            layer.weight_scale,
            group_layout,
            out,
            bias=bias_2d,
            group_size=layer.group_size,
        )
        return out.reshape(*orig_shape, n)


class W4A8HeadProxy:
    """W4A8 LM head proxy constructed without mutating ``head``."""

    def __init__(self, head: torch.nn.Module, group_size: int) -> None:
        self.tp_size = head.tp_size
        self.shard_indices = head.shard_indices
        self.output_size_per_partition, self.input_size_per_partition = (
            head.weight.shape
        )
        self.group_size = group_size
        self.weight, self.weight_scale = _quantize_head(
            head.weight.detach(), group_size=group_size
        )
        device = head.weight.device
        starts = torch.zeros(
            _W4A8_LM_HEAD_MAX_CACHED_M + 1, dtype=torch.int32, device=device
        )
        ends = torch.arange(
            _W4A8_LM_HEAD_MAX_CACHED_M + 1, dtype=torch.int32, device=device
        )
        self._group_layout_table = torch.stack((starts, ends), dim=1).contiguous()
        self.quant_method = _W4A8HeadLinearMethod()

    @torch.inference_mode()
    def refresh(self, head: torch.nn.Module) -> None:
        """Keep the proxy identity and captured tensor addresses on reload."""
        if (
            head.weight.shape
            != (self.output_size_per_partition, self.input_size_per_partition)
            or head.weight.device != self.weight.device
            or head.tp_size != self.tp_size
            or head.shard_indices != self.shard_indices
        ):
            raise ValueError("W4A8 head layout changed during weight reload")
        weight, scale = _quantize_head(head.weight.detach(), group_size=self.group_size)
        self.weight.copy_(weight)
        self.weight_scale.copy_(scale)


class _W8A8TargetLMHeadLinearMethod:
    """Per-token dynamic INT8 x per-channel INT8 (TN) target LM head."""

    def apply(
        self,
        layer: W8A8HeadProxy,
        x: torch.Tensor,
        bias: torch.Tensor | None = None,
    ) -> torch.Tensor:
        orig_shape = x.shape[:-1]
        k = x.shape[-1]
        n = layer.output_size_per_partition
        x_2d = x.reshape(-1, k).contiguous()
        if x_2d.shape[0] == 0:
            return torch.empty((*orig_shape, n), dtype=x.dtype, device=x.device)
        x_q, x_s = ixf_ops.scaled_int8_quant(x_2d)
        out = ixf_ops.w8a8(
            x_q,
            layer.weight,
            x_s,
            layer.weight_scale,
            bias=bias,
            format="TN",
            out_dtype=x.dtype,
        )
        return out.reshape(*orig_shape, n)


class W8A8HeadProxy:
    """Target-only W8A8 INT8 LM head proxy; original lm_head stays untouched."""

    def __init__(self, head: torch.nn.Module) -> None:
        self.tp_size = head.tp_size
        self.shard_indices = head.shard_indices
        self.quant_method = _W8A8TargetLMHeadLinearMethod()
        w = head.weight
        n, k = w.shape
        self.weight = torch.empty((n, k), dtype=torch.int8, device=w.device)
        self.weight_scale = torch.empty((n,), dtype=torch.float32, device=w.device)
        self.refresh(head)

    @torch.inference_mode()
    def refresh(self, head: torch.nn.Module) -> None:
        w = head.weight
        if (
            w.shape != self.weight.shape
            or w.device != self.weight.device
            or head.tp_size != self.tp_size
            or head.shard_indices != self.shard_indices
        ):
            raise ValueError("W8A8 head layout changed during weight reload")
        n, k = w.shape
        self.output_size_per_partition = n
        self.input_size_per_partition = k
        step = 8192
        for n0 in range(0, n, step):
            n1 = min(n0 + step, n)
            wf = w[n0:n1].float()
            amax = wf.abs().amax(dim=1)
            sc = torch.where(amax > 0, amax / 127.0, torch.ones_like(amax))
            self.weight_scale[n0:n1] = sc
            self.weight[n0:n1] = (
                torch.round(wf / sc.unsqueeze(1)).clamp(-127, 127).to(torch.int8)
            )


def refresh_target(model) -> None:
    head = model.lm_head
    weight = getattr(head, "weight", None)
    if weight is None or weight.is_meta:
        return
    proxy = model._lm_head_proxy
    if proxy is not None:
        proxy.refresh(head)
        return
    if config.target_w4():
        gs = config.target_group()
        if gs not in W4A8_VALID_GROUP_SIZES:
            raise ValueError(f"Unsupported target W4A8 group size: {gs}")
        if supports_w4_head(weight, gs):
            model._lm_head_proxy = W4A8HeadProxy(head, gs)
        else:
            logger.warning_once(
                "GLM Target W4A8 unsupported for local shape %s and group %d, keeping original head",
                tuple(weight.shape),
                gs,
            )
    elif config.target_w8() and _eligible(weight, 16):
        model._lm_head_proxy = W8A8HeadProxy(head)
    if (
        model._lm_head_proxy is not None
        and not ilu_envs.VLLM_ILU_SUPPRESS_W4A8_QUANT_LOG
    ):
        logger.info_once("GLM Target selected %s", type(model._lm_head_proxy).__name__)


def refresh_draft(layer, head, quant_config, use_fp8: bool) -> None:
    from ..fp8_mtp import _Fp8DraftLMHeadProxy

    # Never free the registered source. Both partial transfers and a full
    # checkpoint reload still depend on its loader, shape and storage.
    gs = config.draft_group()
    policy = (gs, use_fp8)
    if hasattr(layer, "_w4_head_policy"):
        if layer._w4_head_policy != policy:
            raise ValueError("Changing the MTP head configuration requires recapture")
        # Reuse the precision actually selected at first load (including fallback).
        if layer._fp8_head_proxy is not None:
            layer._fp8_head_proxy.refresh(head)
        return
    if layer._fp8_head_proxy is not None:
        raise ValueError("Cannot enable W4A8 on an active FP8 MTP head")
    w = head.weight
    proxy = None
    if supports_w4_head(w, gs):
        try:
            proxy = W4A8HeadProxy(head, gs)
        except (RuntimeError, ValueError, ImportError) as exc:
            logger.warning_once("GLM W4A8 draft projection unavailable: %s", exc)
    if proxy is None:
        if use_fp8 and _eligible(w, 32) and w.shape[1] % 64 == 0:
            proxy = _Fp8DraftLMHeadProxy(head, quant_config)
        logger.warning_once(
            "GLM Draft W4A8 fallback for local shape %s, group %d: %s",
            tuple(w.shape),
            gs,
            type(proxy).__name__ if proxy is not None else "original head",
        )
    elif not ilu_envs.VLLM_ILU_SUPPRESS_W4A8_QUANT_LOG:
        logger.info_once("GLM Draft selected W4A8 head (group %d)", gs)
    layer._fp8_head_proxy = proxy
    layer._w4_head_policy = policy
