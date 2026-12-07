# SPDX-License-Identifier: Apache-2.0
"""Strict checkpoint parameter audits distinguish derived scales from missing weights."""

import pytest
import torch
from vllm.model_executor.layers.quantization.kv_cache import KVCacheScaleParameter

from vllm_iluvatar.models.step5.model import _checkpoint_parameter_audit


@pytest.mark.parametrize("cache_dtype", ["auto", "fp8"])
def test_real_kv_placeholders_follow_cache_contract(cache_dtype):
    root = torch.nn.Module()
    root.attn = torch.nn.Module()
    root.attn.kv_cache_dtype = cache_dtype
    root.weight = torch.nn.Parameter(torch.ones(2))
    for name in ("q_scale", "k_scale", "v_scale", "prob_scale"):
        setattr(root.attn, name, KVCacheScaleParameter())
    for name in ("q_zero_point", "k_zero_point", "v_zero_point"):
        setattr(root.attn, name, torch.nn.Parameter(torch.zeros(1)))
    expected, exemptions = _checkpoint_parameter_audit(root)
    assert "weight" in expected
    scales = {
        f"attn.{name}" for name in ("q_scale", "k_scale", "v_scale", "prob_scale")
    }
    zeros = {
        f"attn.{name}" for name in ("q_zero_point", "k_zero_point", "v_zero_point")
    }
    if cache_dtype == "auto":
        assert set(exemptions) == scales | zeros and expected == {"weight"}
    else:
        assert set(exemptions) == zeros and expected == scales | {"weight"}


def test_same_scale_names_are_not_a_blanket_exemption():
    root = torch.nn.Module()
    root.k_scale = torch.nn.Parameter(torch.ones(()))
    root.weight_scale = torch.nn.Parameter(torch.ones(2))
    root.fp4_scale = torch.nn.Parameter(torch.ones(2))
    root.fp4_scale.ilu_derived_at_load = True
    expected, exemptions = _checkpoint_parameter_audit(root)
    assert expected == {"k_scale", "weight_scale"} and exemptions == ["fp4_scale"]


@pytest.mark.parametrize(
    "experts,dim,nn_ready,stable_ready",
    [
        (16, 4096, False, True),
        (32, 4096, True, True),
        (32, 96, True, False),
        (17, 96, False, False),
    ],
)
def test_router_weight_preparation_respects_both_gemm_contracts(
    experts, dim, nn_ready, stable_ready
):
    from types import SimpleNamespace

    from vllm_iluvatar.models.step5.native_layers import Step5GateLinear

    layer = SimpleNamespace(
        is_unquantized=True,
        bias=None,
        weight=torch.ones((experts, dim), dtype=torch.float32),
    )
    Step5GateLinear.prepare_native_weights(layer)
    assert (layer._prepared_router_weight is not None) == nn_ready
    assert (layer._prepared_router_weight_nt is not None) == stable_ready
    assert layer._native_weights_ready


@pytest.mark.parametrize("pending", [False, True])
def test_online_staging_is_drained_before_allocator_reclaim(
    monkeypatch, tmp_path, pending
):
    from types import SimpleNamespace

    from safetensors.torch import save_file

    from vllm_iluvatar.models.step5.online_moe_loader import Step5OnlineExpertLoader

    names = {
        f"model.layers.0.moe.{projection}.{suffix}": torch.empty(1)
        for projection in ("gate_proj", "up_proj", "down_proj")
        for suffix in ("weight", "weight_scale_inv")
    }
    save_file(names, tmp_path / "weights.safetensors")
    device = torch.device("cuda:1")
    method = SimpleNamespace(
        _hidden_size=1,
        _intermediate_size=1,
        _staging={},
        _pending_units=lambda: pending,
        _conversions=0,
    )
    loader = Step5OnlineExpertLoader.__new__(Step5OnlineExpertLoader)
    loader.root = tmp_path
    loader.layers = {
        0: SimpleNamespace(
            quant_method=method, w13_weight=SimpleNamespace(device=device)
        )
    }
    loader.owned = {0: []}
    loader.index = dict.fromkeys(names, "weights.safetensors")
    loader.expected = {name: (1,) for name in names}
    loader.suffixes = {0: ("weight", "weight_scale_inv")}
    loader.expected_dtype = {name: torch.float8_e4m3fn for name in names}
    loader.completed = set()
    events = []
    monkeypatch.setattr(torch.cuda, "synchronize", lambda dev: events.append(dev))
    monkeypatch.setattr(torch.cuda, "empty_cache", lambda: events.append("reclaim"))
    if pending:
        with pytest.raises(RuntimeError, match="staging was not released"):
            loader._load_layer(0, None, None)
        assert events == [device]
        assert not loader.completed
    else:
        loader._load_layer(0, None, None)
        assert events == [device, "reclaim"]
        assert loader.completed == {0}
