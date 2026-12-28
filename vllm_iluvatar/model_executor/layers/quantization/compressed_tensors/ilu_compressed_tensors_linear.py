# SPDX-License-Identifier: Apache-2.0
"""Select native Linear methods from compressed-tensors checkpoint metadata."""


def get_linear_method(quant_config, layer_name, scheme):
    from vllm_iluvatar.ilu_util.arch import cuda_arch

    arch = cuda_arch()
    if arch not in ("ivcore11", "ivcore30"):
        raise ValueError("Mixed INT4/FP8 execution requires ivcore11 or ivcore30")

    if quant_config._is_block_fp8_linear(scheme):
        from vllm_iluvatar.model_executor.layers.quantization.backends.fp8.linear import (
            IluFp8LinearMethod,
        )
        from vllm_iluvatar.model_executor.layers.quantization.configs.fp8 import (
            IluFp8Config,
        )

        fp8 = IluFp8Config.from_config(
            {
                "quant_method": "fp8",
                "activation_scheme": "dynamic",
                "weight_block_size": list(scheme["weights"].block_structure),
            }
        )
        return IluFp8LinearMethod(fp8)

    if quant_config._is_packed_int4_group128(scheme):
        from vllm_iluvatar.model_executor.layers.quantization.backends.w4a8.packed_int4_linear import (
            IluPackedInt4Group128LinearMethod,
        )

        return IluPackedInt4Group128LinearMethod()

    raise quant_config._unsupported_scheme(layer_name, scheme)
