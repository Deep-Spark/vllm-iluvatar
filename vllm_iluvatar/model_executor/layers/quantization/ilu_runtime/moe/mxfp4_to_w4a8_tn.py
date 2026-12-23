# SPDX-License-Identifier: Apache-2.0
"""Bounded MXFP4 loading with the TN/v2 W4A8 compute method.

Note: This explicit ``additional_config.ilu_quant`` method is the sole
remaining tracked legacy bridge to ``IluCompressedTensorsW4A8Int8MoEMethod``
under ``ilu_runtime/``. Independent online MXFP4->W4A8 execution lives in
``backends/fp4/mxfp4_moe.py`` + ``IxInferW4A8Backend``.
"""

from vllm_iluvatar.model_executor.layers.quantization.backends.w4a8.layout import (
    pack_int4 as _pack_int4,
)
from vllm_iluvatar.model_executor.layers.quantization.compressed_tensors.compressed_tensors_moe.ilu_compressed_tensors_moe_w4a8_int8 import (
    IluCompressedTensorsW4A8Int8MoEMethod,
)
from vllm_iluvatar.model_executor.layers.quantization.ilu_runtime.registry import (
    IluvatarQuantRegistry,
)

from ._mxfp4_w4a8 import _IluMxfp4W4A8Loader, _quantize_mxfp4_to_int4

__all__ = [
    "IluMxfp4ToW4A8TNOnlineMoEMethod",
    "quantize_mxfp4_to_w4a8_tn",
]


def quantize_mxfp4_to_w4a8_tn(weight, block_scale):
    """TN/v2 applies factor 18 in the kernel; store the INT8 channel scale."""
    q4, channel, _ = _quantize_mxfp4_to_int4(weight, block_scale)
    return _pack_int4(q4), channel.T.contiguous()


@IluvatarQuantRegistry.register_method
class IluMxfp4ToW4A8TNOnlineMoEMethod(
    _IluMxfp4W4A8Loader, IluCompressedTensorsW4A8Int8MoEMethod
):
    """MXFP4 streaming loader with the existing TN/v2 compute method."""

    _format = "TN"
    _pack_version = 2
    _quantize_shard = staticmethod(quantize_mxfp4_to_w4a8_tn)
