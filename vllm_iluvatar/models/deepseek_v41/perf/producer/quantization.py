# SPDX-License-Identifier: Apache-2.0
"""Preserve the pre-PERF producer's grouped wo_a policy per model."""

from copy import copy
from functools import partial

from vllm_iluvatar import envs
from vllm_iluvatar.model_executor.layers.quantization.configs.deepseek.v41_fp8 import (
    IluDeepseekV41Bf16DequantLinearMethod,
    IluDeepseekV41FP8Config,
)


def _producer_method(config, original, layer, prefix):
    method = original(layer, prefix)
    if not prefix.endswith(".wo_a"):
        return method
    from vllm_iluvatar.model_executor.layers.quantization.backends.grouped_bmm.deepseek_v4_wo_a import (
        IluDeepseekV41Fp8GroupedInt8Method,
    )

    if not isinstance(method, IluDeepseekV41Fp8GroupedInt8Method):
        return method
    from vllm_iluvatar.model_executor.layers.quantization.ilu_runtime.config import (
        resolve_ilu_runtime_method,
    )

    default = IluDeepseekV41Bf16DequantLinearMethod(config)
    runtime = resolve_ilu_runtime_method(
        base_quant_config=config,
        original_method=default,
        original_disposition="quantized",
        layer=layer,
        prefix=prefix,
    )
    return default if runtime is None else runtime


def producer_config(vllm_config):
    quant = vllm_config.quant_config
    if (
        not isinstance(quant, IluDeepseekV41FP8Config)
        or envs.VLLM_ILU_DS41_IVCORE30_FP8_WOA_INT8
    ):
        return vllm_config
    local = copy(vllm_config)
    local.quant_config = copy(quant)
    local.quant_config.get_quant_method = partial(
        _producer_method, local.quant_config, local.quant_config.get_quant_method
    )
    return local
