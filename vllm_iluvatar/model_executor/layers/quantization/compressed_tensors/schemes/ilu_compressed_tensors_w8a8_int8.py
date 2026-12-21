# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Iluvatar W8A8 INT8 compressed-tensors linear scheme."""

from __future__ import annotations

from collections.abc import Callable
from types import SimpleNamespace
from typing import Any

import ixformer.inference.functions as ixf_ops
import torch
from compressed_tensors.quantization import QuantizationStrategy
from ixformer.inference.functions import w8a8_gemm, w8a8_gemv
from ixformer.inference.functions.ops.gemm.int8.w8a8_shapes import (
    w8a8_perf_gemv_supported,
)
from vllm import _custom_ops as ops
from vllm.logger import init_logger
from vllm.model_executor.layers.linear import LinearMethodBase
from vllm.model_executor.layers.quantization.compressed_tensors.schemes.compressed_tensors_scheme import (  # noqa: E501
    CompressedTensorsScheme,
)
from vllm.model_executor.layers.quantization.utils import replace_parameter
from vllm.model_executor.layers.quantization.utils.w8a8_utils import (
    convert_to_channelwise,
)
from vllm.model_executor.parameter import (
    BasevLLMParameter,
    ChannelQuantScaleParameter,
    ModelWeightParameter,
    PerTensorScaleParameter,
)

from vllm_iluvatar.model_executor.layers.quantization.compressed_tensors.ilu_utils import (  # noqa: E501
    W8A8GemmInfo,
    pad_tensor,
    replace_with_padded,
    unpad_tensor,
)

logger = init_logger(__name__)


def _w8a8_ixformer_perf(
    input: torch.Tensor,
    weight: torch.Tensor,
    i_scales: torch.Tensor,
    w_scales: torch.Tensor,
    bias: torch.Tensor | None = None,
    output: torch.Tensor | None = None,
    format: str = "TN",
    persistent: bool = False,
    out_dtype: torch.dtype | None = None,
):
    """CQ native TN GEMV via the ``w8a8`` facade (``backend="ixformer_perf"``).

    ``w8a8_gemv`` is the ixinfer path and still caps M at 16. Measured PERF
    cutovers (17 / 33 / 65) target ``ixformer_perf`` (M up to 64, or 16 for
    ``(32768, 1024)``), which requires 2D TN input. Flatten leading dims so
    rank-3 activations match that contract.
    """
    del persistent
    orig_leading = input.shape[:-1]
    x2d = input.reshape(-1, input.shape[-1])
    out2d = None if output is None else output.reshape(-1, output.shape[-1])
    result = ixf_ops.w8a8(
        x2d,
        weight,
        i_scales,
        w_scales,
        bias,
        output=out2d,
        format=format,
        out_dtype=out_dtype,
        backend="ixformer_perf",
    )
    if output is not None:
        return output
    return result.view(*orig_leading, result.shape[-1])


def _mixed_quantization_strategy(mix_type: str):
    if mix_type.upper() == "TENSOR":
        return QuantizationStrategy.TENSOR
    if mix_type.upper() == "CHANNEL":
        return QuantizationStrategy.CHANNEL
    return None


class IluCompressedTensorsW8A8Int8(CompressedTensorsScheme):
    def __init__(
        self,
        strategy: str,
        is_static_input_scheme: bool,
        input_symmetric: bool,
        ilu_params: dict[str, Any] | None = None,
    ):
        ilu_params = ilu_params or {}
        mixed_strategy = ilu_params.get("mixed_strategy", None)
        assert mixed_strategy is not None
        self.strategy = _mixed_quantization_strategy(mixed_strategy)
        if self.strategy != QuantizationStrategy.CHANNEL:
            raise ValueError(
                "IluCompressedTensorsW8A8Int8 only supports channel-wise quantization"
            )
        self.is_static_input_scheme = is_static_input_scheme
        self.input_symmetric = input_symmetric
        self.layer_param_names = [
            "weight",
            "weight_scale",
            "input_scale",
            "input_zero_point",
            "azp_adj",
        ]
        self.config = SimpleNamespace(
            is_channelwise=(self.strategy == QuantizationStrategy.CHANNEL),
            is_static_input_scheme=self.is_static_input_scheme,
            input_symmetric=self.input_symmetric,
        )
        from vllm_iluvatar.ilu_util.arch import cuda_arch

        self.arch = cuda_arch()
        self.format = ilu_params.get("gemm_format", "")
        assert self.format in ["TN", "NN"], f"Invalid format:{self.format}"
        self.format_override: str | None = None
        self.perf_mode = ilu_params.get("gemm_mode", "")
        assert self.perf_mode in ["NORMAL", "PERF"], (
            f"Invalid perf_mode:{self.perf_mode}"
        )
        logger.info_once(
            f"[IluCompressedTensorsW8A8Int8] perf_mode:{self.perf_mode} arch:{self.arch}"
        )

        self.perf_table = {
            "ivcore30": {
                # n, k -- small-M rows use explicit backend="ixformer_perf"
                # (CQ TN GEMV); larger M uses w8a8_gemm. Cutoffs match measured
                # native kernels (M up to 64, except (32768, 1024) capped at 16).
                (2048, 7168): {
                    "format": "TN",
                    "func": [(0, _w8a8_ixformer_perf), (65, w8a8_gemm)],
                },
                (4096, 1536): {
                    "format": "TN",
                    "func": [(0, _w8a8_ixformer_perf), (33, w8a8_gemm)],
                },
                # deepseekv4 pro tp8
                (8192, 1536): {
                    "format": "TN",
                    "func": [(0, _w8a8_ixformer_perf), (17, w8a8_gemm)],
                },
                (7168, 2048): {
                    "format": "TN",
                    "func": [(0, _w8a8_ixformer_perf), (17, w8a8_gemm)],
                },
                (768, 7168): {
                    "format": "TN",
                    "func": [(0, _w8a8_ixformer_perf), (65, w8a8_gemm)],
                },
                (7168, 384): {
                    "format": "TN",
                    "func": [
                        (0, _w8a8_ixformer_perf),
                        (17, w8a8_gemm),
                    ],
                },
                # deepseekv4 pro tp4
                (16384, 1536): {
                    "format": "TN",
                    "func": [(0, _w8a8_ixformer_perf), (17, w8a8_gemm)],
                },
                (7168, 4096): {
                    "format": "TN",
                    "func": [(0, _w8a8_ixformer_perf), (33, w8a8_gemm)],
                },
                (1536, 7168): {
                    "format": "TN",
                    "func": [(0, _w8a8_ixformer_perf), (65, w8a8_gemm)],
                },
                (7168, 768): {
                    "format": "TN",
                    "func": [(0, _w8a8_ixformer_perf), (17, w8a8_gemm)],
                },
                # deepseekv4 flash
                (512, 4096): {
                    "format": "TN",
                    "func": [(0, _w8a8_ixformer_perf), (33, w8a8_gemm)],
                },
                (1024, 4096): {
                    "format": "TN",
                    "func": [(0, _w8a8_ixformer_perf), (33, w8a8_gemm)],
                },
                (1536, 4096): {
                    "format": "TN",
                    "func": [(0, _w8a8_ixformer_perf), (33, w8a8_gemm)],
                },
                (2048, 4096): {
                    "format": "TN",
                    "func": [(0, _w8a8_ixformer_perf), (65, w8a8_gemm)],
                },
                (4096, 256): {
                    "format": "TN",
                    "func": [(0, _w8a8_ixformer_perf), (2, w8a8_gemm)],
                },
                (4096, 512): {
                    "format": "TN",
                    "func": [(0, _w8a8_ixformer_perf), (17, w8a8_gemm)],
                },
                (4096, 1024): {
                    "format": "TN",
                    "func": [(0, _w8a8_ixformer_perf), (17, w8a8_gemm)],
                },
                (4096, 2048): {
                    "format": "TN",
                    "func": [(0, _w8a8_ixformer_perf), (33, w8a8_gemm)],
                },
                (4096, 4096): {
                    "format": "TN",
                    "func": [(0, _w8a8_ixformer_perf), (65, w8a8_gemm)],
                },
                (4096, 8192): {
                    "format": "TN",
                    "func": [(0, _w8a8_ixformer_perf), (65, w8a8_gemm)],
                },
                (8192, 1024): {
                    "format": "TN",
                    "func": [(0, _w8a8_ixformer_perf), (17, w8a8_gemm)],
                },
                (16384, 1024): {
                    "format": "TN",
                    "func": [(0, _w8a8_ixformer_perf), (17, w8a8_gemm)],
                },
                (32768, 1024): {
                    "format": "TN",
                    "func": [(0, _w8a8_ixformer_perf), (17, w8a8_gemm)],
                },
            },
            "ivcore11": {
                # deepseekv4 flash attn.wq_b / attn.wo_b (TP1).
                # Prefill on BI-V150: TN beats the 64-aligned NN fallback.
                (32768, 1024): {
                    "format": "TN",
                    "func": [(0, w8a8_gemv), (9, w8a8_gemm)],
                },
                (4096, 8192): {
                    "format": "TN",
                    "func": [(0, w8a8_gemv), (17, w8a8_gemm)],
                },
                # Select GEMV/GEMM here; ixformer/ixinfer selects the GEMM tile.
                # Shared gate/up: TP4 / TP2 / TP1.
                (1152, 5120): {
                    "format": "NN",
                    "func": [(0, w8a8_gemv), (17, w8a8_gemm)],
                },
                (2304, 5120): {
                    "format": "NN",
                    "func": [(0, w8a8_gemm)],
                },
                (4608, 5120): {
                    "format": "NN",
                    "func": [(0, w8a8_gemm)],
                },
                # Shared down: TP4 / TP2 / TP1.
                (5120, 576): {
                    "format": "NN",
                    "func": [(0, w8a8_gemv), (17, w8a8_gemm)],
                },
                (5120, 1152): {
                    "format": "NN",
                    "func": [(0, w8a8_gemm)],
                },
                (5120, 2304): {
                    "format": "NN",
                    "func": [(0, w8a8_gemm)],
                },
                # Replicated Q-A/KV and indexer Q-B.
                (1792, 5120): {
                    "format": "NN",
                    "func": [(0, w8a8_gemm)],
                },
                (4096, 1280): {
                    "format": "NN",
                    "func": [(0, w8a8_gemm)],
                },
                # Attention O-B: TP4 / TP2 / TP1.
                (5120, 2048): {
                    "format": "NN",
                    "func": [(0, w8a8_gemv), (17, w8a8_gemm)],
                },
                (5120, 4096): {
                    "format": "NN",
                    "func": [(0, w8a8_gemm)],
                },
                (5120, 8192): {
                    "format": "NN",
                    "func": [(0, w8a8_gemm)],
                },
                # Attention Q-B: TP2 / TP1.
                (16384, 1280): {
                    "format": "NN",
                    "func": [(0, w8a8_gemv), (17, w8a8_gemm)],
                },
                (32768, 1280): {
                    "format": "NN",
                    "func": [(0, w8a8_gemv), (17, w8a8_gemm)],
                },
                # Replicated DSpark main projection.
                (5120, 15360): {
                    "format": "NN",
                    "func": [(0, w8a8_gemm)],
                },
                # GLM5Next shared experts and dense MLP.
                (4096, 4096): {
                    "format": "NN",
                    "func": [(0, w8a8_gemv), (2, w8a8_gemm)],
                },
                (4096, 2048): {
                    "format": "NN",
                    "func": [(0, w8a8_gemm)],
                },
                (24576, 4096): {
                    "format": "NN",
                    "func": [(0, w8a8_gemv), (17, w8a8_gemm)],
                },
                (4096, 12288): {
                    "format": "NN",
                    "func": [(0, w8a8_gemm)],
                },
                # GLM-5.4 (hidden=6144, q_lora=2048, kv_lora=512, TP1/TP2/TP4/TP8/TP16):
                # Measured on BI-V150S (ivcore11): w8a8_gemm (NN) beats w8a8_gemv by
                # 1.6x-2.3x across M=1..48 on all shapes below.
                # Replicated projections (fused_qkv_a_proj, indexer wk).
                (2624, 6144): {
                    "format": "NN",
                    "func": [(0, w8a8_gemm)],
                },
                (128, 6144): {
                    "format": "NN",
                    "func": [(0, w8a8_gemm)],
                },
                # Attention q_b_proj: TP16 / TP8 / TP2 / TP1 (TP4 (4096,2048) above).
                (1024, 2048): {
                    "format": "NN",
                    "func": [(0, w8a8_gemm)],
                },
                (2048, 2048): {
                    "format": "NN",
                    "func": [(0, w8a8_gemm)],
                },
                (8192, 2048): {
                    "format": "NN",
                    "func": [(0, w8a8_gemm)],
                },
                (16384, 2048): {
                    "format": "NN",
                    "func": [(0, w8a8_gemm)],
                },
                (768, 2048): {
                    "format": "NN",
                    "func": [(0, w8a8_gemm)],
                },
                (1536, 2048): {
                    "format": "NN",
                    "func": [(0, w8a8_gemm)],
                },
                # Attention o_proj: TP16 / TP8 / TP4 / TP2 / TP1.
                (6144, 1024): {
                    "format": "NN",
                    "func": [(0, w8a8_gemm)],
                },
                (6144, 2048): {
                    "format": "NN",
                    "func": [(0, w8a8_gemm)],
                },
                (6144, 4096): {
                    "format": "NN",
                    "func": [(0, w8a8_gemm)],
                },
                (6144, 8192): {
                    "format": "NN",
                    "func": [(0, w8a8_gemm)],
                },
                (6144, 16384): {
                    "format": "NN",
                    "func": [(0, w8a8_gemm)],
                },
                # Shared experts gate_up_proj & down_proj: TP16 / TP8 / TP4 / TP2 / TP1.
                (256, 6144): {
                    "format": "NN",
                    "func": [(0, w8a8_gemm)],
                },
                (512, 6144): {
                    "format": "NN",
                    "func": [(0, w8a8_gemm)],
                },
                (1024, 6144): {
                    "format": "NN",
                    "func": [(0, w8a8_gemm)],
                },
                (2048, 6144): {
                    "format": "NN",
                    "func": [(0, w8a8_gemm)],
                },
                (4096, 6144): {
                    "format": "NN",
                    "func": [(0, w8a8_gemm)],
                },
                (6144, 128): {
                    "format": "NN",
                    "func": [(0, w8a8_gemm)],
                },
                (6144, 256): {
                    "format": "NN",
                    "func": [(0, w8a8_gemm)],
                },
                (6144, 512): {
                    "format": "NN",
                    "func": [(0, w8a8_gemm)],
                },
                # Dense MLP gate_up_proj & down_proj + MTP eh_proj: TP16 / TP8 / TP4 / TP2 / TP1.
                (1536, 6144): {
                    "format": "NN",
                    "func": [(0, w8a8_gemm)],
                },
                (3072, 6144): {
                    "format": "NN",
                    "func": [(0, w8a8_gemm)],
                },
                (6144, 6144): {
                    "format": "NN",
                    "func": [(0, w8a8_gemm)],
                },
                (12288, 6144): {
                    "format": "NN",
                    "func": [(0, w8a8_gemm)],
                },
                (24576, 6144): {
                    "format": "NN",
                    "func": [(0, w8a8_gemm)],
                },
                (6144, 768): {
                    "format": "NN",
                    "func": [(0, w8a8_gemm)],
                },
                (6144, 1536): {
                    "format": "NN",
                    "func": [(0, w8a8_gemm)],
                },
                (6144, 3072): {
                    "format": "NN",
                    "func": [(0, w8a8_gemm)],
                },
                (6144, 12288): {
                    "format": "NN",
                    "func": [(0, w8a8_gemm)],
                },
                # GLM-5.4 draft W8A8 lm_head (vocab=154880, hidden=6144): TP16/TP8/TP4/TP2/TP1 + 64-padded N.
                (9680, 6144): {
                    "format": "TN",
                    "func": [(0, w8a8_gemm)],
                },
                (9728, 6144): {
                    "format": "NN",
                    "func": [(0, w8a8_gemm)],
                },
                (19360, 6144): {
                    "format": "TN",
                    "func": [(0, w8a8_gemm)],
                },
                (19392, 6144): {
                    "format": "NN",
                    "func": [(0, w8a8_gemm)],
                },
                (38720, 6144): {
                    "format": "NN",
                    "func": [(0, w8a8_gemm)],
                },
                (77440, 6144): {
                    "format": "NN",
                    "func": [(0, w8a8_gemm)],
                },
                (154880, 6144): {
                    "format": "NN",
                    "func": [(0, w8a8_gemm)],
                },
            },
        }

    def _get_layer_params(
        self, layer: torch.nn.Module
    ) -> tuple[
        torch.Tensor,
        torch.Tensor,
        torch.Tensor | None,
        torch.Tensor | None,
        torch.Tensor | None,
    ]:
        w_q, w_s, i_s, i_zp, azp_adj = self.layer_param_names
        return (
            getattr(layer, w_q),
            getattr(layer, w_s),
            getattr(layer, i_s, None),
            getattr(layer, i_zp, None),
            getattr(layer, azp_adj, None),
        )

    def _get_perf_entry(self, n: int, k: int):
        """Look up perf_table by arch, then by (n, k). Returns None if missing."""
        arch_table = self.perf_table.get(self.arch)
        if not arch_table:
            return None
        return arch_table.get((n, k))

    def _choose_format(self, n: int, k: int) -> str:
        """Choose weight layout format. In PERF mode, use perf_table if shape
        matches; otherwise fall back to auto-selection."""
        format_override = getattr(self, "format_override", None)
        if format_override is not None:
            assert format_override in ("TN", "NN"), f"Invalid format:{format_override}"
            if format_override == "NN" and (n % 64 != 0 or k % 64 != 0):
                logger.warning_once(
                    "[IluCompressedTensorsW8A8Int8] format_override=NN requires "
                    "64-aligned (n, k), falling back to TN for n=%d k=%d",
                    n,
                    k,
                )
                return "TN"
            return format_override
        if self.perf_mode == "PERF":
            entry = self._get_perf_entry(n, k)
            if entry is not None:
                return entry["format"]
        if n % 64 == 0 and k % 64 == 0:
            return "NN"
        return "TN"

    def _get_perf_func(self, n: int, k: int, m: int):
        """In PERF mode, select the best kernel for the given m from
        perf_table for the loaded weight layout. Returns None when the PERF
        choice does not apply, signalling the caller to use the default w8a8
        path. CQ always uses that public path.

        ``m`` is the kernel batch after flattening leading dims
        (``numel // k``), not ``x.shape[0]``.
        """
        # CQ uses the shared backend registry, which prefers ixmm. Keep the
        # layout selection separate from the legacy PERF kernel thresholds.
        if self.arch == "ivcore30" or self.perf_mode != "PERF":
            return None
        entry = self._get_perf_entry(n, k)
        if entry is None or entry["format"] != self.gemm_info.format_str:
            return None
        func_list = entry["func"]
        chosen = None
        for min_m, fn in func_list:
            if m >= min_m:
                chosen = fn
        assert chosen is not None, (
            f"No kernel found for arch:{self.arch} n:{n} k:{k} m:{m} "
            f"func_list:{func_list}"
        )
        if (
            chosen is _w8a8_ixformer_perf
            and m > 0
            and not w8a8_perf_gemv_supported(m, n, k)
        ):
            return w8a8_gemm
        return chosen

    @staticmethod
    def _kernel_m(x: torch.Tensor) -> int:
        """Batch size seen by ``ixformer_perf`` / ``w8a8_gemm`` after flatten.

        Both paths consume ``input.view(-1, k)``, so M is ``numel // k``.
        Rank-3+ activations split that batch across leading dims; using
        ``shape[0]`` undercounts M and can pick the GEMV past its legal
        batch (64, or 16 for ``(32768, 1024)``).
        """
        return x.numel() // x.shape[-1]

    @classmethod
    def get_min_capability(cls) -> int:
        # turing and up
        return 75

    def create_weights(
        self,
        layer: torch.nn.Module,
        output_partition_sizes: list[int],
        input_size_per_partition: int,
        params_dtype: torch.dtype,
        weight_loader: Callable,
        **kwargs,
    ):
        layer.logical_widths = output_partition_sizes

        # WEIGHT
        # TN format
        weight = ModelWeightParameter(
            data=torch.empty(
                sum(output_partition_sizes), input_size_per_partition, dtype=torch.int8
            ),
            input_dim=1,
            output_dim=0,
            weight_loader=weight_loader,
        )

        layer.register_parameter("weight", weight)

        # WEIGHT SCALE
        if self.strategy == QuantizationStrategy.CHANNEL:
            weight_scale = ChannelQuantScaleParameter(
                data=torch.empty((sum(output_partition_sizes), 1), dtype=torch.float32),
                output_dim=0,
                weight_loader=weight_loader,
            )
        else:
            assert self.strategy == QuantizationStrategy.TENSOR
            weight_scale = PerTensorScaleParameter(
                data=torch.empty(len(output_partition_sizes), dtype=torch.float32),
                weight_loader=weight_loader,
            )
        layer.register_parameter("weight_scale", weight_scale)

        # INPUT SCALE
        input_zero_point = None
        input_scale = None
        if self.is_static_input_scheme:
            input_scale = BasevLLMParameter(
                data=torch.empty(1, dtype=torch.float32), weight_loader=weight_loader
            )
            if not self.input_symmetric:
                # Note: compressed-tensors stores the zp using the same dtype
                # as the weights
                # AZP loaded as int8 but used as int32
                input_zero_point = BasevLLMParameter(
                    data=torch.empty(1, dtype=torch.int8), weight_loader=weight_loader
                )

        layer.register_parameter("input_zero_point", input_zero_point)
        layer.register_parameter("input_scale", input_scale)
        if not hasattr(layer, "azp_adj"):
            layer.register_parameter("azp_adj", None)

    # Checkpoints are serialized in compressed-tensors format, which is
    # different from the format the kernel may want. Handle repacking here.
    def process_weights_after_loading(self, layer: torch.nn.Module) -> None:
        w_q_name, w_s_name, i_s_name, i_zp_name, azp_adj_name = self.layer_param_names
        config = self.config
        # WEIGHT
        weight = getattr(layer, w_q_name)
        n, k = weight.shape
        self.format = self._choose_format(n, k)
        logger.info_once(
            f"[IluCompressedTensorsW8A8Int8 process_weights_after_loading] choose format:{self.format} n:{n} k:{k}"
        )

        if self.format == "NN":
            self.gemm_info = W8A8GemmInfo(
                format_str="NN",
                k=k,
                n=n,
            )
            replace_parameter(
                layer,
                w_q_name,
                torch.nn.Parameter(weight.data.t().contiguous(), requires_grad=False),
            )
        else:
            self.gemm_info = W8A8GemmInfo(
                format_str="TN",
                k=k,
                n=n,
            )
            replace_with_padded(
                layer,
                w_q_name,
                self.gemm_info.get_pad_weight_shape(),
                pad_value=0,
                log_prefix="[IluCompressedTensorsW8A8Int8 process_weights_after_loading weight]",
            )

        # BIAS (optional)
        # Keep bias aligned with padded N so epilogue can read contiguous
        # tensors without shape mismatch on the padded channels.
        if getattr(layer, "bias", None) is not None:
            replace_with_padded(
                layer,
                "bias",
                (self.gemm_info.get_pad_n(),),
                pad_value=0,
                log_prefix="[IluCompressedTensorsW8A8Int8 process_weights_after_loading bias]",
            )

        # WEIGHT SCALE
        # Cutlass kernels support only per-tensor and per-channel.
        # If we have a fused module (QKV, MLP) with per tensor scales (thus N
        # scales being passed to the kernel), convert to the per-channel case.
        is_fused_module = len(layer.logical_widths) > 1
        weight_scale = getattr(layer, w_s_name)
        if is_fused_module and not config.is_channelwise:
            weight_scale = convert_to_channelwise(weight_scale, layer.logical_widths)
        replace_parameter(
            layer,
            w_s_name,
            torch.nn.Parameter(weight_scale.data, requires_grad=False),
        )

        if (
            self.strategy == QuantizationStrategy.CHANNEL
            and weight_scale.shape[0] != self.gemm_info.get_pad_n()
        ):
            target_shape = (self.gemm_info.get_pad_n(), weight_scale.shape[1])
            replace_with_padded(
                layer,
                w_s_name,
                target_shape,
                pad_value=1,
                log_prefix="[IluCompressedTensorsW8A8Int8 process_weights_after_loading weight_scale]",
            )

        # INPUT SCALE
        if config.is_static_input_scheme:
            input_scale = getattr(layer, i_s_name)

            if config.input_symmetric:
                replace_parameter(
                    layer,
                    i_s_name,
                    torch.nn.Parameter(input_scale.max(), requires_grad=False),
                )
                setattr(layer, i_zp_name, None)
            else:
                input_zero_point = getattr(layer, i_zp_name)

                # reconstruct the ranges
                int8_traits = torch.iinfo(torch.int8)
                azps = input_zero_point.to(dtype=torch.int32)
                range_max = (input_scale * (int8_traits.max - azps)).max()
                range_min = (input_scale * (int8_traits.min - azps)).min()

                scale = (range_max - range_min) / (int8_traits.max - int8_traits.min)
                replace_parameter(
                    layer, i_s_name, torch.nn.Parameter(scale, requires_grad=False)
                )

                # AZP loaded as int8 but used as int32
                azp = (int8_traits.min - range_min / scale).to(dtype=torch.int32)
                replace_parameter(
                    layer, i_zp_name, torch.nn.Parameter(azp, requires_grad=False)
                )

        # azp_adj is the AZP adjustment term, used to account for weights.
        # It does not depend on scales or azp, so it is the same for
        # static and dynamic quantization.
        # For more details, see csrc/quantization/w8a8/cutlass/Epilogues.md
        # https://github.com/vllm-project/vllm/blob/main/csrc/quantization/w8a8/cutlass/Epilogues.md
        if not config.input_symmetric:
            weight = getattr(layer, w_q_name)
            azp_adj = weight.sum(dim=0, keepdim=True, dtype=torch.int32)
            if config.is_static_input_scheme:
                # cutlass_w8a8 requires azp to be folded into azp_adj
                # in the per-tensor case
                azp_adj = getattr(layer, i_zp_name) * azp_adj
            setattr(
                layer,
                azp_adj_name,
                torch.nn.Parameter(azp_adj, requires_grad=False),
            )

    def apply_weights(
        self, layer: torch.nn.Module, x: torch.Tensor, bias: torch.Tensor | None
    ) -> torch.Tensor:
        w_q, w_s, i_s, i_zp, azp_adj = self._get_layer_params(layer)

        # ops.scaled_int8_quant supports both dynamic and static quant:
        # * dynamic, i_s is None and x_s computed from x.
        # * static, i_s is scalar and x_s is i_s.
        symmetric = azp_adj is None
        if isinstance(x, tuple):
            # unpack tensor which has been quantified
            x_q, x_s, out_dtype = x
            x_zp = None
        else:
            out_dtype = x.dtype
            x_q, x_s, x_zp = ops.scaled_int8_quant(
                x.contiguous(), i_s, i_zp, symmetric=symmetric
            )

        if x_zp is not None:
            # Currently, static is always per-tensor and dynamic is per-token
            static = i_zp is not None
            azp = None if static else x_zp
            return ops.cutlass_scaled_mm_azp(
                x_q,
                w_q,
                scale_a=x_s,
                scale_b=w_s,
                out_dtype=out_dtype,
                azp_adj=azp_adj,
                azp=azp,
                bias=bias,
            )

        # pad tensor
        if x_q.shape[-1] != self.gemm_info.pad_k:
            if x_q.dim() == 2:
                x_q = pad_tensor(x_q, self.gemm_info.pad_k)
            else:
                padding = self.gemm_info.pad_k - x_q.shape[-1]
                x_q = torch.nn.functional.pad(
                    x_q, (0, padding), mode="constant", value=0
                )

        # w8a8 call
        if x_q.dim() == 2:
            out = torch.empty(
                (x_q.shape[0], self.gemm_info.get_pad_n()),
                dtype=out_dtype,
                device=x_q.device,
            )
        elif x_q.dim() == 3:
            out = torch.empty(
                (*x_q.shape[:-1], self.gemm_info.get_pad_n()),
                dtype=out_dtype,
                device=x_q.device,
            )
        else:
            raise ValueError(
                "IluCompressedTensorsW8A8Int8 only supports 2D or 3D inputs, "
                f"got {x_q.dim()}D"
            )

        kernel_m = self._kernel_m(x_q)
        perf_fn = self._get_perf_func(self.gemm_info.n, self.gemm_info.k, kernel_m)
        if perf_fn is not None:
            perf_fn(
                x_q,
                w_q,
                x_s,
                w_s,
                bias,
                output=out,
                format=self.gemm_info.format_str,
                out_dtype=out_dtype,
            )
        else:
            gemm_input, gemm_output = x_q, out
            if self.arch == "ivcore30" and x_q.dim() == 3:
                # A linear shares one 2D weight across all leading dimensions.
                # Present it as GEMM so the registry can select ixmm directly.
                gemm_input = x_q.reshape(-1, x_q.shape[-1])
                gemm_output = out.view(-1, out.shape[-1])
            ixf_ops.w8a8(
                gemm_input,
                w_q,
                x_s,
                w_s,
                bias,
                format=self.gemm_info.format_str,
                output=gemm_output,
                out_dtype=out_dtype,
            )

        # unpad tensor
        if out.dim() == 2:
            out = unpad_tensor(out, self.gemm_info.get_n(), contiguous=True)
        else:
            out = out[..., : self.gemm_info.get_n()].contiguous()
        return out


class IluW8A8OnlineLinearMethod(LinearMethodBase):
    """Load BF16 weights, then delegate execution to the W8A8 scheme.

    An optional trailing set of output rows stays BF16, for merged projections
    such as KDA QKV/B/F/G. The original method owns checkpoint loading and TP
    sharding; the scheme owns packing, activation quantization and dispatch.
    """

    def __init__(
        self, original, quantized_rows: int | None = None, *, cat_output: bool = True
    ):
        self.original = original
        self.quantized_rows = quantized_rows
        self.cat_output = cat_output
        self.scheme = IluCompressedTensorsW8A8Int8(
            strategy="channel",
            is_static_input_scheme=False,
            input_symmetric=True,
            ilu_params={
                "mixed_strategy": "CHANNEL",
                "gemm_format": "NN",
                "gemm_mode": "PERF",
            },
        )

    def create_weights(self, *args, **kwargs):
        return self.original.create_weights(*args, **kwargs)

    def process_weights_after_loading(self, layer):
        self.original.process_weights_after_loading(layer)
        weight = layer.weight.detach()
        if weight.dtype != torch.bfloat16 or weight.ndim != 2:
            raise ValueError("Online W8A8 requires a 2D BF16 weight")
        rows = weight.shape[0] if self.quantized_rows is None else self.quantized_rows
        if not 0 < rows <= weight.shape[0]:
            raise ValueError("Quantized row count must be within the projection weight")
        # Quantize in row chunks to avoid 3x full-matrix FP32 transient peak
        # on large vocabulary heads (e.g. [77440, 6144] -> ~5.4 GiB peak).
        quantized = torch.empty(
            (rows, weight.shape[1]), dtype=torch.int8, device=weight.device
        )
        scale = torch.empty((rows, 1), dtype=torch.float32, device=weight.device)
        chunk_rows = 4096
        for start in range(0, rows, chunk_rows):
            end = min(start + chunk_rows, rows)
            w_chunk = weight[start:end].float()
            s_chunk = w_chunk.abs().amax(dim=1, keepdim=True).clamp_min(1e-12) / 127.0
            scale[start:end].copy_(s_chunk)
            quantized[start:end].copy_(
                (w_chunk / s_chunk).round().clamp(-127, 127).to(torch.int8)
            )
            del w_chunk, s_chunk
        if self.quantized_rows is not None:
            layer.register_buffer(
                "bf16_tail_weight", weight[rows:].contiguous().clone()
            )
        layer.weight = torch.nn.Parameter(quantized, requires_grad=False)
        layer.register_parameter(
            "weight_scale", torch.nn.Parameter(scale, requires_grad=False)
        )
        layer.logical_widths = [rows]
        self.scheme.process_weights_after_loading(layer)

    def apply_parts(self, layer, flat):
        """Return the W8A8 output and optional BF16 tail for a 2D input."""
        if flat.ndim != 2:
            raise ValueError("Online W8A8 projection parts require a 2D input")
        w8a8_in = flat
        if (
            self.quantized_rows is None
            and flat.is_cuda
            and flat.is_contiguous()
            and flat.dtype == torch.bfloat16
        ):
            from vllm_iluvatar.model_executor.kernels.linear.scaled_mm.ilu_fp8_block_scaled_mm import (
                lookup_activation_prequant,
            )

            prequant = lookup_activation_prequant(flat)
            if (
                prequant is not None
                and prequant[0].dtype == torch.int8
                and prequant[0].shape == flat.shape
            ):
                w8a8_in = (prequant[0], prequant[1], flat.dtype)
        output = self.scheme.apply_weights(layer, w8a8_in, bias=None)
        tail = None
        if self.quantized_rows is not None:
            if flat.is_cuda and self.scheme.arch in ("ivcore30", "ivcore11"):
                tail = ixf_ops.linear(flat, layer.bf16_tail_weight)
            else:
                tail = torch.nn.functional.linear(flat, layer.bf16_tail_weight)
        return output, tail

    def apply(self, layer, x, bias=None):
        if bias is not None:
            raise ValueError("Online W8A8 mixed projections do not support bias")
        flat = x.reshape(-1, x.shape[-1])
        output, tail = self.apply_parts(layer, flat)
        if tail is not None:
            if not self.cat_output:
                return (
                    output.view(*x.shape[:-1], output.shape[-1]),
                    tail.view(*x.shape[:-1], tail.shape[-1]),
                )
            output = torch.cat((output, tail), dim=-1)
        return output.view(*x.shape[:-1], output.shape[-1])
