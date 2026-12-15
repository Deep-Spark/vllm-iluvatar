# SPDX-License-Identifier: Apache-2.0
from types import SimpleNamespace

import torch

from vllm_iluvatar.v1.worker.gpu.model_runner import bind_kv_cache_scale


def test_scale_binding_preserves_layer_order_and_shared_views():
    flash = [torch.ones(2), torch.zeros(2), None]
    mla = [torch.ones(2, 2)]
    mamba = [None]
    scales = {
        "layers.10.attn": flash,
        "layers.2.mamba": mamba,
        "layers.3.attn": mla,
        "layers.0.attn": flash,
    }
    layers = {name: SimpleNamespace() for name in scales}
    runner = []
    bind_kv_cache_scale(scales, layers, runner, num_attn_module=1)

    for actual, expected in zip(runner, [flash, mamba, mla, flash], strict=True):
        assert actual is expected
    for name, entry in scales.items():
        assert layers[name].kv_cache_scale is entry

    replacement = [torch.zeros(2, 2)]
    bind_kv_cache_scale({"layers.3.attn": replacement}, layers, [], num_attn_module=1)
    assert layers["layers.3.attn"].kv_cache_scale is replacement


def test_empty_scale_map_leaves_unquantized_layers_untouched():
    layer = SimpleNamespace()
    runner = []
    bind_kv_cache_scale({}, {"layers.0.attn": layer}, runner, num_attn_module=1)
    assert not runner
    assert not hasattr(layer, "kv_cache_scale")
