# SPDX-License-Identifier: Apache-2.0
"""Strict checkpoint parameter audits distinguish derived scales from missing weights."""

import pytest
import torch
from vllm.model_executor.layers.quantization.kv_cache import KVCacheScaleParameter

from vllm_iluvatar.ilu_util.arch import is_ivcore11, is_ivcore30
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


def test_router_refresh_reuses_prepared_buffers_with_same_layout():
    from types import SimpleNamespace

    from vllm_iluvatar.models.step5.native_layers import Step5GateLinear

    layer = SimpleNamespace(
        is_unquantized=True,
        bias=None,
        weight=torch.ones((32, 4096), dtype=torch.float32),
    )
    assert Step5GateLinear.prepare_native_weights(layer)
    prepared_nn = layer._prepared_router_weight
    prepared_nt = layer._prepared_router_weight_nt
    layer.weight = torch.full_like(layer.weight, 2.0)
    assert not Step5GateLinear.prepare_native_weights(layer)
    assert layer._prepared_router_weight is prepared_nn
    assert layer._prepared_router_weight_nt is prepared_nt
    assert torch.all(prepared_nt.float() == 2)
    assert torch.all(prepared_nn.float() == 2)


@pytest.mark.skipif(
    not torch.cuda.is_available() or not (is_ivcore11() or is_ivcore30()),
    reason="requires an ivcore11/ivcore30 GPU",
)
def test_sequential_loads_refresh_native_router_output():
    from vllm_iluvatar.models.step5.model import Step5ForCausalLM
    from vllm_iluvatar.models.step5.native_layers import Step5GateLinear

    gate = Step5GateLinear.__new__(Step5GateLinear)
    torch.nn.Module.__init__(gate)
    gate.register_buffer("_prepared_router_weight", None, persistent=False)
    gate.register_buffer("_prepared_router_weight_nt", None, persistent=False)
    gate._native_weights_ready = False
    gate.is_unquantized = True
    gate.bias = None
    gate.return_bias = False
    gate.weight = torch.nn.Parameter(
        torch.ones((32, 4096), dtype=torch.float32, device="cuda"),
        requires_grad=False,
    )

    layer = torch.nn.Module()
    layer.use_moe = True
    layer.moe = torch.nn.Module()
    layer.moe.gate = gate

    model = Step5ForCausalLM.__new__(Step5ForCausalLM)
    torch.nn.Module.__init__(model)
    model.model = torch.nn.Module()
    model.model.layers = torch.nn.ModuleList([layer])
    model.model.start_layer = 0
    model.model.end_layer = 1

    weight_name = "model.layers.0.moe.gate.weight"
    inputs = torch.ones((8, 4096), dtype=torch.bfloat16, device="cuda")

    model.load_weights([(weight_name, torch.ones((32, 4096), dtype=torch.float32))])
    prepared = gate._prepared_router_weight_nt
    assert prepared is not None
    assert torch.equal(
        gate.forward(inputs), torch.full((8, 32), 4096.0, device="cuda")
    )

    model.load_weights(
        [(weight_name, torch.full((32, 4096), 2.0, dtype=torch.float32))]
    )
    assert gate._prepared_router_weight_nt is prepared
    assert torch.all(prepared.float() == 2)
    assert torch.equal(
        gate.forward(inputs), torch.full((8, 32), 8192.0, device="cuda")
    )


def test_router_layout_change_drops_v2_full_graphs():
    from types import SimpleNamespace

    from vllm.config.compilation import CUDAGraphMode
    from vllm.v1.worker.gpu.cudagraph_utils import CudaGraphManager

    from vllm_iluvatar.ilu_util.cudagraph_registry import (
        register_cuda_graph_manager,
    )
    from vllm_iluvatar.models.step5.model import Step5ForCausalLM
    from vllm_iluvatar.models.step5.native_layers import Step5GateLinear

    gate = Step5GateLinear.__new__(Step5GateLinear)
    torch.nn.Module.__init__(gate)
    gate.register_buffer("_prepared_router_weight", None, persistent=False)
    gate.register_buffer("_prepared_router_weight_nt", None, persistent=False)
    gate._native_weights_ready = False
    gate.is_unquantized = True
    gate.bias = None
    gate.weight = torch.nn.Parameter(
        torch.ones((32, 4096), dtype=torch.float32),
        requires_grad=False,
    )
    layer = SimpleNamespace(use_moe=True, moe=SimpleNamespace(gate=gate))
    model = Step5ForCausalLM.__new__(Step5ForCausalLM)
    torch.nn.Module.__init__(model)
    model.model = SimpleNamespace(layers=[layer], start_layer=0, end_layer=1)

    manager = CudaGraphManager.__new__(CudaGraphManager)
    manager.graphs = {object(): object()}
    manager._graphs_captured = True
    manager._candidates = {}
    manager._lora_dispatch_map = {}
    manager._max_lora_case = 0
    register_cuda_graph_manager(manager)

    model._prepare_moe_native_routers()
    gate.weight.data.fill_(2.0)
    model._prepare_moe_native_routers(refresh=True)
    assert manager.graphs and manager._graphs_captured

    gate.weight.data.fill_(3.001)
    model._prepare_moe_native_routers(refresh=True)
    assert not manager.graphs
    assert not manager._graphs_captured
    assert manager.dispatch(4, 4, 1, 0).cg_mode == CUDAGraphMode.NONE


@pytest.mark.skipif(
    not torch.cuda.is_available() or not (is_ivcore11() or is_ivcore30()),
    reason="requires an ivcore11/ivcore30 GPU",
)
def test_step5_router_replay_tracks_same_layout_and_drops_on_layout_switch():
    from types import SimpleNamespace

    from vllm.config.compilation import CUDAGraphMode
    from vllm.v1.worker.gpu.cudagraph_utils import CudaGraphManager

    from vllm_iluvatar.ilu_util.cudagraph_registry import (
        register_cuda_graph_manager,
    )
    from vllm_iluvatar.models.step5.model import Step5ForCausalLM
    from vllm_iluvatar.models.step5.native_layers import Step5GateLinear

    gate = Step5GateLinear.__new__(Step5GateLinear)
    torch.nn.Module.__init__(gate)
    gate.register_buffer("_prepared_router_weight", None, persistent=False)
    gate.register_buffer("_prepared_router_weight_nt", None, persistent=False)
    gate._native_weights_ready = False
    gate.is_unquantized = True
    gate.bias = None
    gate.return_bias = False
    gate.weight = torch.nn.Parameter(
        torch.ones((32, 4096), dtype=torch.float32, device="cuda"),
        requires_grad=False,
    )
    layer = SimpleNamespace(use_moe=True, moe=SimpleNamespace(gate=gate))
    model = Step5ForCausalLM.__new__(Step5ForCausalLM)
    torch.nn.Module.__init__(model)
    model.model = SimpleNamespace(layers=[layer], start_layer=0, end_layer=1)
    model._prepare_moe_native_routers()

    inputs = torch.ones((8, 4096), dtype=torch.bfloat16, device="cuda")
    warmup = torch.cuda.Stream()
    warmup.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(warmup):
        for _ in range(3):
            gate.forward(inputs)
    torch.cuda.current_stream().wait_stream(warmup)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        output = gate.forward(inputs)
    torch.cuda.synchronize()
    torch.testing.assert_close(output, torch.full((8, 32), 4096.0, device="cuda"))

    desc = object()
    manager = CudaGraphManager.__new__(CudaGraphManager)
    manager.graphs = {desc: graph}
    manager._graphs_captured = True
    manager._candidates = {}
    manager._lora_dispatch_map = {}
    manager._max_lora_case = 0
    register_cuda_graph_manager(manager)

    gate.weight.data.fill_(2.0)
    model._prepare_moe_native_routers(refresh=True)
    assert desc in manager.graphs and manager._graphs_captured
    graph.replay()
    torch.cuda.synchronize()
    torch.testing.assert_close(output, torch.full((8, 32), 8192.0, device="cuda"))

    gate.weight.data.fill_(3.001)
    model._prepare_moe_native_routers(refresh=True)
    assert not manager.graphs
    assert not manager._graphs_captured
    assert manager.dispatch(4, 4, 1, 0).cg_mode == CUDAGraphMode.NONE
    eager = gate.forward(inputs)
    expected = torch.nn.functional.linear(inputs.float(), gate.weight.float())
    torch.testing.assert_close(eager, expected)
