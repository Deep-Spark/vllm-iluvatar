# SPDX-License-Identifier: Apache-2.0
"""Check NN v1 loading against the original signed codes, independent of ixFormer."""

import subprocess
import sys

import pytest
import torch

from vllm_iluvatar.model_executor.layers.quantization.backends.w4a8.packed_int4_linear import (
    IluPackedInt4Group128LinearMethod,
)
from vllm_iluvatar.model_executor.layers.quantization.backends.w4a8.packed_int4_utils import (
    dequantize_group128,
    group128_scales,
    pack_nn_v1,
    unpack_codes,
    validate_packed_shape,
)


@pytest.mark.parametrize("k", [128, 256, 3072])
def test_group128_linear_layout(k):
    n = 128
    gen = torch.Generator().manual_seed(128)
    codes = torch.randint(-8, 8, (n, k), dtype=torch.int8, generator=gen)
    digits = codes.int().unflatten(-1, (-1, 8)) + 8
    packed = (digits << (torch.arange(8) * 4)).sum(-1).int()
    scales = torch.rand(n, k // 128, generator=gen).bfloat16()
    layer = torch.nn.Module()
    method = IluPackedInt4Group128LinearMethod()
    method.create_weights(layer, k, [n], k, n, torch.bfloat16)
    layer.weight_packed.copy_(packed)
    layer.weight_scale.copy_(scales)
    method.process_weights_after_loading(layer)

    assert torch.equal(layer.weight_scale, scales.T.float())
    assert layer.weight_scale.is_contiguous()
    assert torch.equal(layer.weight_packed, pack_nn_v1(packed[None])[0])
    halves = layer.weight_packed.view(k, n // 32, 16)
    values = torch.cat((halves << 4 >> 4, halves >> 4), dim=-1)
    decoded = values.view(k // 32, 2, 16, n // 32, 2, 16).transpose(1, 4)
    assert torch.equal(decoded.reshape(k, n).T, codes)
    expected = codes.float() * scales.float().repeat_interleave(128, -1)
    assert torch.equal(dequantize_group128(packed, scales), expected.bfloat16())


def test_group128_rejects_invalid_checkpoint():
    packed = torch.zeros(128, 16, dtype=torch.int32)
    with pytest.raises(TypeError):
        unpack_codes(packed.short())
    with pytest.raises(ValueError):
        validate_packed_shape(packed, torch.tensor([128, 256]))
    with pytest.raises(ValueError):
        pack_nn_v1(packed[:, :8])
    with pytest.raises(TypeError):
        group128_scales(packed, 128, 2048)
    with pytest.raises(ValueError):
        dequantize_group128(packed, torch.ones(128, 2))


def test_packed_int4_moe_plugin_registration():
    # A prior automatic selection in this process could hide a missing import.
    subprocess.run(
        [
            sys.executable,
            "-c",
            """
from vllm_iluvatar import register_general
register_general()
from vllm_iluvatar.model_executor.layers.quantization import IluvatarQuantRegistry

name = "IluPackedInt4Group128MoE"
method = IluvatarQuantRegistry.get_method(name)
assert method is not None and method.__name__ == name
""",
        ],
        check=True,
        timeout=120,
    )
