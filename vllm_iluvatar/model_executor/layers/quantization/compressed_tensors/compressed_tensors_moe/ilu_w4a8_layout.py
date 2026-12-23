# SPDX-License-Identifier: Apache-2.0
"""Compatibility re-export for lossless W4A8 v2 packed-weight layout conversion.

The canonical implementation lives in
``vllm_iluvatar.model_executor.layers.quantization.backends.w4a8.layout``.
"""

from vllm_iluvatar.model_executor.layers.quantization.backends.w4a8.layout import (
    repack_w4a8_tn_to_nn,
)

__all__ = ["repack_w4a8_tn_to_nn"]
