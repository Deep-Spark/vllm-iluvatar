# SPDX-License-Identifier: Apache-2.0
"""Regression coverage for the packed FP8 activation and routing layout."""

from functools import partial
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch
import triton
from conftest import requires_corex30

from vllm_iluvatar import envs
from vllm_iluvatar.model_executor.layers.fused_moe.ilu_fp8_packed_dispatch import (
    _pack_quantized_routes,
    _quantize_and_pack_routes,
    _unpack_route_metadata,
    expand_prequantized_input,
)

HIDDEN_SIZE = 5120
TOP_K = 6
PACKET_STRIDE = HIDDEN_SIZE + 4 + TOP_K * 8


@pytest.mark.parametrize(
    "name",
    [
        "VLLM_ILU_V41_PACKED_FP8_DISPATCH",
        "VLLM_ILU_V41_PACKED_FP8_FUSED_QUANT",
        "VLLM_ILU_V41_DECODE_MOE_MODE1",
    ],
)
def test_switches_are_runtime_readers_with_legacy_precedence(name, monkeypatch):
    legacy = name.replace("VLLM_ILU_", "VLLM_", 1)
    monkeypatch.delenv(name, raising=False)
    monkeypatch.delenv(legacy, raising=False)
    assert getattr(envs, name) is False
    monkeypatch.setenv(legacy, "1")
    assert getattr(envs, name) is True
    assert getattr(envs, legacy) is True
    monkeypatch.setenv(name, "0")
    assert getattr(envs, name) is False
    assert getattr(envs, legacy) is False
    monkeypatch.setenv(name, "1")
    assert getattr(envs, name) is True


@pytest.mark.parametrize(("route", "top_k"), [("plain", 3), ("hash", 6), ("vision", 6)])
@pytest.mark.parametrize(("dp", "tp"), [(8, 1), (4, 2)])
def test_routes_before_gather_and_consumes_mainline_packet(
    monkeypatch, route, top_k, dp, tp
):
    from vllm_iluvatar.model_executor.layers.fused_moe import (
        ilu_fp8_packed_dispatch as packed,
    )
    from vllm_iluvatar.models.deepseek_v41.model import IluDeepseekV41MoE

    owner = IluDeepseekV41MoE.__new__(IluDeepseekV41MoE)
    torch.nn.Module.__init__(owner)
    from vllm_iluvatar.model_executor.layers.quantization.backends.fp4.mxfp4_moe import (
        IluMxfp4MoEMethod,
    )

    layer = SimpleNamespace(
        forward_modular=Mock(), w13_weight=torch.empty(1, dtype=torch.uint8)
    )
    quant = IluMxfp4MoEMethod.__new__(IluMxfp4MoEMethod)
    quant.ilu_compute_backend = "ixmm_fp4fp8"
    router = SimpleNamespace(
        _hash_indices_table=True if route == "hash" else None,
        bias_vl=True if route == "vision" else None,
        select_experts=Mock(),
    )
    owner.experts = SimpleNamespace(
        routed_experts=layer,
        router=router,
        gate=lambda x: (x, None),
        _quant_method=quant,
        moe_config=SimpleNamespace(
            experts_per_token=top_k,
            is_sequence_parallel=False,
            moe_parallel_config=SimpleNamespace(enable_eplb=False),
        ),
    )
    ctx = SimpleNamespace(dp_metadata=SimpleNamespace(all_ranks_decode_only=True))
    group = SimpleNamespace(
        world_size=dp,
        all_gatherv=Mock(side_effect=lambda x, **kw: x.repeat(dp, 1)),
        device_communicator=SimpleNamespace(ixfd_group=object()),
    )
    gather = Mock(side_effect=lambda out, x, **kw: out.copy_(x.repeat(dp, 1)))
    monkeypatch.setattr(packed.ixfd, "all_gather_into_tensor", gather)
    monkeypatch.setattr(packed, "get_tensor_model_parallel_world_size", lambda: tp)
    for name in ("moe_ep_pack_fp8_routed", "moe_ep_unpack_fp8_routed_meta"):
        op = getattr(packed.ops, name)
        monkeypatch.setattr(packed.ops, name, partial(op, backend="torch"))

    x = torch.ones((2, HIDDEN_SIZE), dtype=torch.bfloat16)
    tokens = torch.tensor([17, 31], dtype=torch.int32)
    ids = tokens[:, None] + torch.arange(top_k, dtype=torch.int32)
    weights = torch.arange(2 * top_k, dtype=torch.float32).view_as(ids)
    router.select_experts.return_value = weights, ids
    # A ragged step must fall back on all ranks before any collective or routing.
    assert (
        packed.maybe_packed_experts(owner, x, tokens, ctx, group, [1] + [2] * (dp - 1))
        is None
    )
    router.select_experts.assert_not_called()
    group.all_gatherv.assert_not_called()
    gather.assert_not_called()
    result, route_ids = packed.maybe_packed_experts(
        owner, x, tokens, ctx, group, [2] * dp
    )
    assert result is layer.forward_modular.return_value
    assert router.select_experts.call_args.kwargs["input_ids"] is (
        None if route == "plain" else tokens
    )
    if tp == 1:
        assert group.all_gatherv.call_args.kwargs == {"dim": 0, "sizes": [2] * dp}
        gather.assert_not_called()
    else:
        group.all_gatherv.assert_not_called()
        assert gather.call_args.kwargs == {
            "group": group.device_communicator.ixfd_group,
            "async_op": True,
        }
    args = layer.forward_modular.call_args.kwargs
    assert route_ids is args["topk_ids"]
    rows, offset, dtype = args["x"]
    assert offset == HIDDEN_SIZE and dtype == x.dtype
    assert rows.shape[0] == dp * 2 and rows.dtype == torch.float8_e4m3fn
    torch.testing.assert_close(args["topk_ids"], ids.repeat(dp, 1))
    torch.testing.assert_close(args["topk_weights"], weights.repeat(dp, 1))


@pytest.mark.parametrize(("dp", "tp"), [(1, 8), (2, 4), (4, 2), (8, 1), (16, 1)])
@pytest.mark.parametrize(
    ("backend", "eplb"),
    [("ixmm_w4a8", False), ("ixinfer_w4a8", False), ("ixmm_fp4fp8", True)],
)
def test_ineligible_experts_fall_back_before_routing(
    monkeypatch, dp, tp, backend, eplb
):
    from vllm_iluvatar.model_executor.layers.fused_moe import (
        ilu_fp8_packed_dispatch as packed,
    )
    from vllm_iluvatar.model_executor.layers.quantization.backends.fp4.mxfp4_moe import (
        IluMxfp4MoEMethod,
    )
    from vllm_iluvatar.models.deepseek_v41.model import IluDeepseekV41MoE

    quant = IluMxfp4MoEMethod.__new__(IluMxfp4MoEMethod)
    quant.ilu_compute_backend = backend
    owner = IluDeepseekV41MoE.__new__(IluDeepseekV41MoE)
    torch.nn.Module.__init__(owner)
    owner.experts = SimpleNamespace(
        routed_experts=SimpleNamespace(w13_weight=torch.empty(1, dtype=torch.uint8)),
        _quant_method=quant,
        moe_config=SimpleNamespace(
            experts_per_token=TOP_K,
            is_sequence_parallel=False,
            moe_parallel_config=SimpleNamespace(enable_eplb=eplb),
        ),
    )
    monkeypatch.setattr(packed, "get_tensor_model_parallel_world_size", lambda: tp)
    x = torch.empty(24, HIDDEN_SIZE, dtype=torch.bfloat16)
    ctx = SimpleNamespace(dp_metadata=SimpleNamespace(all_ranks_decode_only=True))
    group = SimpleNamespace(world_size=dp, device_communicator=Mock())
    assert packed.maybe_packed_experts(owner, x, None, ctx, group, [24] * dp) is None


def routing(rows):
    indices = torch.arange(rows * TOP_K, device="cuda", dtype=torch.int32).view(
        rows, TOP_K
    )
    weights = torch.rand((rows, TOP_K), device="cuda", dtype=torch.float32)
    return indices, weights


def unpack(packet):
    rows = packet.shape[0]
    scales = torch.empty(rows, device="cuda", dtype=torch.float32)
    indices = torch.empty((rows, TOP_K), device="cuda", dtype=torch.int32)
    weights = torch.empty((rows, TOP_K), device="cuda", dtype=torch.float32)
    _unpack_route_metadata[(rows,)](
        packet,
        scales.view(torch.uint8),
        indices.view(torch.uint8),
        weights.view(torch.uint8),
        HIDDEN_SIZE,
        PACKET_STRIDE,
    )
    return scales, indices, weights


@requires_corex30
@pytest.mark.parametrize("rows", [1, 24, 96])
def test_packet_roundtrip(rows):
    quantized = torch.randn((rows, HIDDEN_SIZE), device="cuda").to(torch.float8_e4m3fn)
    scales = torch.rand(rows, device="cuda", dtype=torch.float32) + 0.01
    indices, weights = routing(rows)
    packet = torch.empty((rows, PACKET_STRIDE), device="cuda", dtype=torch.uint8)
    _pack_quantized_routes[(rows, triton.cdiv(PACKET_STRIDE, 1024))](
        quantized.view(torch.uint8),
        scales.view(torch.uint8),
        indices.view(torch.uint8),
        weights.view(torch.uint8),
        packet,
        HIDDEN_SIZE,
        PACKET_STRIDE,
        1024,
    )
    actual_scales, actual_indices, actual_weights = unpack(packet)
    assert torch.equal(packet[:, :HIDDEN_SIZE], quantized.view(torch.uint8))
    assert torch.equal(actual_scales, scales)
    assert torch.equal(actual_indices, indices)
    assert torch.equal(actual_weights, weights)


@requires_corex30
def test_fused_quantization_matches_fp32_reference():
    rows = 24
    hidden_states = torch.randn(
        (rows, HIDDEN_SIZE), device="cuda", dtype=torch.bfloat16
    )
    hidden_states[0].zero_()
    indices, weights = routing(rows)
    packet = torch.empty((rows, PACKET_STRIDE), device="cuda", dtype=torch.uint8)
    _quantize_and_pack_routes[(rows,)](
        hidden_states,
        indices,
        weights,
        packet,
        HIDDEN_SIZE,
        PACKET_STRIDE,
        8192,
        num_warps=8,
    )
    expected_scales = (hidden_states.float().abs().amax(-1) * (1.0 / 448.0)).clamp_min(
        1.0e-12
    )
    expected_quantized = (
        (hidden_states.float() / expected_scales[:, None])
        .clamp(-448.0, 448.0)
        .to(torch.float8_e4m3fn)
    )
    actual_scales, actual_indices, actual_weights = unpack(packet)
    torch.testing.assert_close(actual_scales, expected_scales, rtol=0, atol=0)
    assert torch.equal(packet[:, :HIDDEN_SIZE], expected_quantized.view(torch.uint8))
    assert torch.equal(actual_indices, indices)
    assert torch.equal(actual_weights, weights)


@requires_corex30
@pytest.mark.parametrize("strided", [False, True])
def test_expand_quantized_rows_preserves_routes_and_padding(strided):
    storage = torch.randn((4, PACKET_STRIDE), device="cuda").to(torch.float8_e4m3fn)
    quantized = storage[:, :HIDDEN_SIZE]
    if not strided:
        quantized = quantized.contiguous()
    scales = torch.tensor([0.5, 1.0, 2.0, 4.0], device="cuda", dtype=torch.float32)
    mapping = torch.tensor([17, -1, 0, 23, 7], device="cuda", dtype=torch.int32)
    output, output_scales = expand_prequantized_input(quantized, scales, mapping, TOP_K)
    tokens = mapping.clamp_min(0).long() // TOP_K
    expected = quantized.view(torch.uint8)[tokens]
    expected[mapping < 0] = 0
    expected_scales = torch.where(mapping >= 0, scales[tokens], 1.0)
    assert torch.equal(output.view(torch.uint8), expected)
    assert torch.equal(output_scales, expected_scales)


def test_prefill_dispatch_does_not_publish_decode_route_ids(monkeypatch):
    from vllm_iluvatar.models.deepseek_v41 import model

    monkeypatch.setenv("VLLM_ILU_V41_PACKED_PREFILL_DISPATCH", "1")
    expected = torch.ones((2, 4))
    monkeypatch.setattr(
        model, "maybe_run_packed_prefill_experts", lambda *args: expected
    )
    out, ids = model.IluDeepseekV41MoE._agrs_routed_experts(
        object(), expected, None, None, None, [2]
    )
    assert out is expected
    assert ids is None


def test_mega_gate_legacy_override_and_missing_operator(monkeypatch):
    from vllm_iluvatar.model_executor.layers.fused_moe import (
        ilu_fp8_packed_dispatch as packed,
    )

    name = "VLLM_ILU_V41_MEGA_GATE"
    monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("ILU_DSV41_MEGA_GATE", "0")
    assert not envs.VLLM_ILU_V41_MEGA_GATE
    monkeypatch.setenv(name, "1")
    assert envs.VLLM_ILU_V41_MEGA_GATE
    # A partial optional installation must not launch an unsupported router.
    import sys

    monkeypatch.setitem(
        sys.modules, "dsv41_kernels.ivcore30", SimpleNamespace(router=SimpleNamespace())
    )
    packed._get_mega_gate_module.cache_clear()
    try:
        assert packed._get_mega_gate_module() is None
    finally:
        packed._get_mega_gate_module.cache_clear()
