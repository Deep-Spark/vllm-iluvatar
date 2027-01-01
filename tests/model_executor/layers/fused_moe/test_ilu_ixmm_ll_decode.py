# SPDX-License-Identifier: Apache-2.0
"""Unit tests for graph-scoped IXMM low-latency MoE decode and fused TP combine."""

from __future__ import annotations

import contextlib
import datetime
import os
import queue
import socket
import traceback
from types import SimpleNamespace
from unittest.mock import MagicMock, Mock

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from conftest import requires_cuda
from vllm.config import CompilationConfig, CompilationMode, CUDAGraphMode

from vllm_iluvatar.model_executor.layers.fused_moe import (
    ilu_fused_moe_ep as ep,
)
from vllm_iluvatar.model_executor.layers.fused_moe import (
    ilu_ixmm_ll_decode as decode,
)
from vllm_iluvatar.model_executor.layers.fused_moe.experts.ilu_compute_backend import (
    MoEComputeConfig,
    MoEComputeSelection,
    MoEWeights,
    MoEWeightSpec,
    make_moe_compute,
)


def _mock_ixmm_ops(uid_size: int = 64) -> SimpleNamespace:
    next_addr = [0x100000]

    def _alloc(size: int) -> int:
        addr = next_addr[0]
        next_addr[0] += max(int(size), 4096)
        return addr

    return SimpleNamespace(
        uid_size=uid_size,
        shmem_get_uid=Mock(return_value=b"x" * uid_size),
        shmem_init=Mock(),
        shmem_alloc=Mock(side_effect=_alloc),
        shmem_free=Mock(),
        dispatch_workspace_size=Mock(return_value=512),
        dispatch_init=Mock(),
        dispatch_send=Mock(),
        dispatch_recv=Mock(),
        combine_workspace_size=Mock(return_value=512),
        combine=Mock(),
        tp_join_workspace_size=Mock(return_value=4096),
        tp_join=Mock(),
    )


def _valid_spec() -> decode.IxmmLLShapeSpec:
    return decode.IxmmLLShapeSpec(
        local_experts=24,
        ep_size=16,
        hidden_size=5120,
        intermediate_size=2304,
        top_k=6,
    )


def _free_tcp_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


@pytest.fixture(autouse=True)
def _stub_tail_pad_guard_for_protocol_tests(monkeypatch):
    monkeypatch.setattr(decode, "_tail_pad_guard_error", lambda: None)


@pytest.mark.parametrize("failing_rank", [0, 1])
def test_missing_interface_on_one_rank_falls_back_before_shmem_init(
    monkeypatch, failing_rank
):
    group = SimpleNamespace(rank_in_group=0, world_size=2, cpu_group=object())
    tp_group = SimpleNamespace(world_size=2, ranks=[0, 1])
    monkeypatch.setenv("VLLM_ILU_V41_IXMM_LL_DECODE", "1")
    monkeypatch.setenv("VLLM_ILU_DISABLE_DEEPEP", "0")

    mock_ops = _mock_ixmm_ops()
    if failing_rank == 0:
        monkeypatch.setattr(
            decode,
            "_load_ixmm_ops",
            Mock(side_effect=ImportError("missing ixmm.comm.shmem_init")),
        )
    else:
        monkeypatch.setattr(decode, "_load_ixmm_ops", lambda: mock_ops)

    def gather(output, vote, *, group):
        peer = (True, "missing ixmm.comm.shmem_init", None)
        output[:] = [vote, peer] if failing_rank == 1 else [peer, vote]

    monkeypatch.setattr(decode.dist, "all_gather_object", gather)
    assert decode.prepare_runtime("cpu", group, _valid_spec(), (2,), tp_group) is None
    mock_ops.shmem_init.assert_not_called()


@pytest.mark.parametrize("rank_with_empty_caps", [0, 1])
def test_empty_graph_plan_still_participates_in_vote(monkeypatch, rank_with_empty_caps):
    group = SimpleNamespace(rank_in_group=0, world_size=2, cpu_group=object())
    tp_group = SimpleNamespace(world_size=2, ranks=[0, 1])
    monkeypatch.setenv("VLLM_ILU_V41_IXMM_LL_DECODE", "1")
    monkeypatch.setenv("VLLM_ILU_DISABLE_DEEPEP", "0")

    mock_ops = _mock_ixmm_ops()
    monkeypatch.setattr(decode, "_load_ixmm_ops", lambda: mock_ops)
    votes = []

    def gather(output, vote, *, group):
        votes.append(vote)
        peer = (True, "no decode graph workspace for this configuration", None)
        output[:] = [vote, peer] if rank_with_empty_caps == 1 else [peer, vote]

    monkeypatch.setattr(decode.dist, "all_gather_object", gather)
    caps = () if rank_with_empty_caps == 0 else (2,)
    assert decode.prepare_runtime("cpu", group, _valid_spec(), caps, tp_group) is None
    assert len(votes) == 1
    mock_ops.shmem_init.assert_not_called()


@pytest.mark.parametrize(
    ("kwargs", "valid"),
    [
        (
            {
                "local_experts": 24,
                "ep_size": 16,
                "hidden_size": 5120,
                "intermediate_size": 2304,
                "top_k": 6,
            },
            True,
        ),
        (
            {
                "local_experts": 16,
                "ep_size": 8,
                "hidden_size": 4096,
                "intermediate_size": 256,
                "top_k": 8,
            },
            True,
        ),
        (
            {
                "local_experts": 16,
                "ep_size": 8,
                "hidden_size": 4096,
                "intermediate_size": 128,
                "top_k": 8,
            },
            False,
        ),
        (
            {
                "local_experts": 24,
                "ep_size": 3,
                "hidden_size": 5120,
                "intermediate_size": 2304,
                "top_k": 6,
            },
            False,
        ),
        (
            {
                "local_experts": 24,
                "ep_size": 16,
                "hidden_size": 5000,
                "intermediate_size": 2304,
                "top_k": 6,
            },
            False,
        ),
        (
            {
                "local_experts": 24,
                "ep_size": 16,
                "hidden_size": 5120,
                "intermediate_size": 1536,
                "top_k": 6,
            },
            False,
        ),
    ],
)
def test_shape_spec_validation_uses_operator_invariants(kwargs, valid):
    spec = decode.IxmmLLShapeSpec(**kwargs)
    if valid:
        spec.validate()
    else:
        with pytest.raises(ValueError):
            spec.validate()


def test_shape_spec_scopes_3072_width_to_swigluoai():
    oai = decode.IxmmLLShapeSpec(
        local_experts=8,
        ep_size=16,
        hidden_size=6144,
        intermediate_size=3072,
        top_k=4,
        activation="swigluoai_uninterleave",
    )
    oai.validate()
    with pytest.raises(ValueError):
        decode.IxmmLLShapeSpec(
            local_experts=8,
            ep_size=16,
            hidden_size=6144,
            intermediate_size=3072,
            top_k=4,
        ).validate()
    with pytest.raises(ValueError):
        decode.IxmmLLShapeSpec(
            local_experts=8,
            ep_size=16,
            hidden_size=6144,
            intermediate_size=3000,
            top_k=4,
            activation="swigluoai_uninterleave",
        ).validate()


def test_ixmm_ll_decode_switch_is_isolated_per_layer(monkeypatch):
    monkeypatch.setenv("VLLM_ILU_V41_IXMM_LL_DECODE", "0")
    monkeypatch.setenv("VLLM_ILU_MINIMAX_M3_IXMM_LL_DECODE", "1")

    v41_layer = SimpleNamespace()
    decode.enable_ixmm_ll_decode(v41_layer, (4,))
    assert decode._ixmm_ll_decode_enabled(v41_layer) is False

    m3_layer = SimpleNamespace()
    decode.enable_ixmm_ll_decode(
        m3_layer,
        (4,),
        switch_env=decode.MINIMAX_M3_IXMM_LL_DECODE_ENV,
    )
    assert decode._ixmm_ll_decode_enabled(m3_layer) is True

    monkeypatch.setenv("VLLM_ILU_V41_IXMM_LL_DECODE", "1")
    monkeypatch.setenv("VLLM_ILU_MINIMAX_M3_IXMM_LL_DECODE", "0")
    assert decode._ixmm_ll_decode_enabled(v41_layer) is True
    assert decode._ixmm_ll_decode_enabled(m3_layer) is False


def test_prepare_model_decode_does_not_bind_other_models_switch(monkeypatch):
    from vllm_iluvatar.model_executor.layers.fused_moe.ilu_fused_moe_ep import (
        IluFusedMoEEP,
    )

    calls = []
    monkeypatch.setattr(
        decode, "maybe_prepare_layer", lambda *args, **kwargs: calls.append(args[0])
    )

    def gather(output, vote, group=None):
        output[:] = [vote] * len(output)

    monkeypatch.setattr(decode.dist, "all_gather_object", gather)
    ep_group = SimpleNamespace(world_size=2, rank_in_group=0, cpu_group=object())
    tp_group = SimpleNamespace(world_size=1)

    def make_model(routed):
        owner = IluFusedMoEEP()
        owner.experts = SimpleNamespace(
            routed_experts=routed,
            shared_experts=object(),
            moe_config=SimpleNamespace(in_dtype=torch.bfloat16),
            _quant_method=SimpleNamespace(
                _compute=object(), _runtime_weights=object()
            ),
        )
        return SimpleNamespace(named_modules=lambda: [("layer", owner)])

    monkeypatch.setenv("VLLM_ILU_V41_IXMM_LL_DECODE", "0")
    monkeypatch.setenv("VLLM_ILU_MINIMAX_M3_IXMM_LL_DECODE", "1")
    v41_layer = SimpleNamespace()
    decode.enable_ixmm_ll_decode(v41_layer, (4,))
    decode.prepare_model_decode(make_model(v41_layer), ep_group, tp_group)
    assert calls == []

    m3_layer = SimpleNamespace()
    decode.enable_ixmm_ll_decode(
        m3_layer, (4,), switch_env=decode.MINIMAX_M3_IXMM_LL_DECODE_ENV
    )
    decode.prepare_model_decode(
        make_model(m3_layer),
        ep_group,
        tp_group,
        switch_env=decode.MINIMAX_M3_IXMM_LL_DECODE_ENV,
    )
    assert calls == [m3_layer]
    calls.clear()
    monkeypatch.setenv("VLLM_ILU_V41_IXMM_LL_DECODE", "1")
    monkeypatch.setenv("VLLM_ILU_MINIMAX_M3_IXMM_LL_DECODE", "0")
    decode.prepare_model_decode(
        make_model(m3_layer),
        ep_group,
        tp_group,
        switch_env=decode.MINIMAX_M3_IXMM_LL_DECODE_ENV,
    )
    assert calls == []

    calls.clear()
    monkeypatch.setenv("VLLM_ILU_V41_IXMM_LL_DECODE", "1")
    monkeypatch.setenv("VLLM_ILU_MINIMAX_M3_IXMM_LL_DECODE", "0")
    decode.prepare_model_decode(make_model(v41_layer), ep_group, tp_group)
    assert calls == [v41_layer]


def test_layer_compatibility_error_rejects_static_input_scales():
    layer = SimpleNamespace(
        w13_bias=None,
        w2_bias=None,
        w13_input_scale=None,
        w2_input_scale=torch.ones(1),
    )
    compute = SimpleNamespace(
        config=SimpleNamespace(global_num_experts=16),
        ixmm_nn_support_error=lambda weights: None,
    )
    spec = decode.IxmmLLShapeSpec(
        local_experts=8,
        ep_size=2,
        hidden_size=512,
        intermediate_size=256,
        top_k=2,
    )
    error = decode._layer_compatibility_error(layer, compute, object(), spec)
    assert error == "static w2_input_scale smooth scales are not supported"


def test_ixmm_fc1_act_quant_oai_passes_packed_dense_contract(monkeypatch):
    from vllm_iluvatar.model_executor.layers.fused_moe.experts import (
        ilu_ixmm_w4a8 as w4a8,
    )

    calls = []

    def fake_fc1_gemm(x, w, sx, sw, layout, out, **kwargs):
        calls.append(("gemm", kwargs))
        assert layout is not None
        for row in layout.tolist():
            start, end = int(row[0]), int(row[1])
            if start < end:
                out[start:end].fill_(1.0)

    def fake_oai(**kwargs):
        calls.append(("oai", kwargs))
        kwargs["i8_output"].fill_(1)
        kwargs["output_scales"].fill_(0.5)
        return kwargs["i8_output"], kwargs["output_scales"]

    backend = SimpleNamespace(
        config=SimpleNamespace(
            activation="swigluoai_uninterleave",
            limit=None,
            alpha=None,
            beta=None,
        ),
        _ixmm_fc1_gemm=fake_fc1_gemm,
    )
    weights = SimpleNamespace(
        w13_weight=torch.zeros((1,), dtype=torch.int8),
        w13_weight_scale=torch.ones((1,), dtype=torch.float32),
    )
    monkeypatch.setattr(w4a8, "is_v4_weight", lambda weight: False)
    monkeypatch.setattr(
        w4a8.ops, "activation_swigluoai_dynamic_scaled_int8", fake_oai
    )
    fc1_out = torch.full((2, 512), 9.0, dtype=torch.bfloat16)
    act_out = torch.empty((2, 256), dtype=torch.int8)
    act_scale_out = torch.empty(2, dtype=torch.float32)
    out, scale = w4a8._run_ixmm_fc1_act_quant(
        backend,
        torch.zeros((2, 512), dtype=torch.bfloat16),
        torch.ones(2, dtype=torch.float32),
        weights,
        torch.tensor([[0, 1, 0], [0, 0, 1]], dtype=torch.int32),
        fc1_out=fc1_out,
        act_out=act_out,
        act_scale_out=act_scale_out,
    )
    assert out is act_out
    assert scale is act_scale_out
    oai = next(kwargs for name, kwargs in calls if name == "oai")
    assert oai["input"] is fc1_out
    assert oai["i8_output"] is act_out
    assert oai["output_scales"] is act_scale_out
    assert oai["output_format"] == 0
    assert oai["uninterleave"] is True
    assert (oai["limit"], oai["alpha"], oai["beta"]) == (7.0, 1.702, 1.0)
    assert torch.equal(fc1_out[0], torch.ones(512, dtype=torch.bfloat16))
    assert torch.equal(fc1_out[1], torch.zeros(512, dtype=torch.bfloat16))


def test_ixmm_oai_quant_defines_unwritten_fc1_rows_across_replays(monkeypatch):
    from types import SimpleNamespace

    from vllm_iluvatar.model_executor.layers.fused_moe.experts import (
        ilu_ixmm_w4a8 as w4a8,
    )

    step = [0.0]
    seen_inputs = []

    def fake_fc1_gemm(x, w, sx, sw, layout, out, **kwargs):
        step[0] += 1.0
        for row in layout.tolist():
            start, end = int(row[0]), int(row[1])
            if start < end:
                out[start:end].fill_(step[0])

    def fake_oai(**kwargs):
        seen_inputs.append(kwargs["input"].clone())
        kwargs["i8_output"].fill_(1)
        kwargs["output_scales"].fill_(0.5)
        return kwargs["i8_output"], kwargs["output_scales"]

    backend = SimpleNamespace(
        config=SimpleNamespace(
            activation="swigluoai_uninterleave",
            limit=None,
            alpha=None,
            beta=None,
        ),
        _ixmm_fc1_gemm=fake_fc1_gemm,
    )
    weights = SimpleNamespace(
        w13_weight=torch.zeros((1,), dtype=torch.int8),
        w13_weight_scale=torch.ones((1,), dtype=torch.float32),
    )
    monkeypatch.setattr(w4a8, "is_v4_weight", lambda weight: False)
    monkeypatch.setattr(
        w4a8.ops, "activation_swigluoai_dynamic_scaled_int8", fake_oai
    )
    rows = 8
    fc1_out = torch.full((rows, 512), 9.0, dtype=torch.bfloat16)
    act_out = torch.empty((rows, 256), dtype=torch.int8)
    act_scale_out = torch.empty(rows, dtype=torch.float32)
    x = torch.zeros((rows, 512), dtype=torch.bfloat16)
    scale_x = torch.ones(rows, dtype=torch.float32)
    # Empty expert, hot-first rows, and non-contiguous hit intervals.
    large_layout = torch.tensor(
        [[1, 3, 2], [5, 7, 0], [0, 0, 1]], dtype=torch.int32
    )
    small_layout = torch.tensor(
        [[2, 3, 1], [4, 4, 0]], dtype=torch.int32
    )

    for layout, expected_active, expected_value in (
        (large_layout, {1, 2, 5, 6}, 1.0),
        (small_layout, {2}, 2.0),
        (large_layout, {1, 2, 5, 6}, 3.0),
    ):
        w4a8._run_ixmm_fc1_act_quant(
            backend,
            x,
            scale_x,
            weights,
            layout,
            fc1_out=fc1_out,
            act_out=act_out,
            act_scale_out=act_scale_out,
        )
        snapshot = seen_inputs[-1]
        for row in range(rows):
            expected = expected_value if row in expected_active else 0.0
            assert torch.equal(
                snapshot[row],
                torch.full((512,), expected, dtype=torch.bfloat16),
            ), f"row {row} after step {len(seen_inputs)}"


def test_w4a8_nn_grouped_support_error_accepts_oai_coefficients(monkeypatch):
    from types import SimpleNamespace

    from vllm_iluvatar.model_executor.layers.fused_moe.experts import (
        ilu_ixmm_w4a8 as ixmm_w4a8,
    )

    monkeypatch.setattr(ixmm_w4a8, "_load_ixmm_graph_group_gemm", lambda: object())
    cfg = SimpleNamespace(
        activation="swigluoai_uninterleave",
        apply_router_weight_on_input=False,
        w13_k=256,
        w2_n=256,
        w2_k=3072,
        hidden=256,
        intermediate=3072,
        local_num_experts=2,
        limit=None,
        alpha=None,
        beta=None,
    )
    backend = SimpleNamespace(config=cfg)
    weights = SimpleNamespace(
        spec=SimpleNamespace(layout="NN", format_id="ixmm_w4a8_nn"),
        w13_weight=torch.zeros(2, 256, 3072, dtype=torch.int8),
        w2_weight=torch.zeros(2, 3072, 128, dtype=torch.int8),
    )
    assert ixmm_w4a8._w4a8_nn_grouped_support_error(backend, weights) is None
    assert not hasattr(backend, "_ixmm_swiglu_quant")
    cfg.limit, cfg.alpha, cfg.beta = 5.0, 1.25, 0.5
    assert ixmm_w4a8._w4a8_nn_grouped_support_error(backend, weights) is None


def test_ixmm_swigluoai_quant_uses_packed_uninterleave(monkeypatch):
    from types import SimpleNamespace

    from vllm_iluvatar.model_executor.layers.fused_moe.experts import (
        ilu_ixmm_w4a8 as ixmm_w4a8,
    )

    calls = []

    def fake_oai(**kwargs):
        calls.append(kwargs)
        return (
            torch.zeros((2, 16), dtype=torch.int8),
            torch.ones((2,), dtype=torch.float32),
        )

    monkeypatch.setattr(
        ixmm_w4a8.ops, "activation_swigluoai_dynamic_scaled_int8", fake_oai
    )
    backend = SimpleNamespace(config=SimpleNamespace(limit=5.0, alpha=1.25, beta=0.5))
    intermediate = torch.zeros((2, 32), dtype=torch.bfloat16)
    out, scale = ixmm_w4a8.IxMMW4A8Backend._swigluoai_quant(backend, intermediate)
    assert out.shape == (2, 16) and scale.shape == (2,)
    assert len(calls) == 1
    call = calls[0]
    assert call["input"] is intermediate
    assert call["output_format"] == 0
    assert call["uninterleave"] is True
    assert (call["limit"], call["alpha"], call["beta"]) == (5.0, 1.25, 0.5)


def test_intermediate_size_128_falls_back_early_while_256_binds(monkeypatch):
    group = SimpleNamespace(rank_in_group=0, world_size=2, cpu_group=object())
    tp_group = SimpleNamespace(world_size=1)
    monkeypatch.setenv("VLLM_ILU_V41_IXMM_LL_DECODE", "1")
    mock_ops = _mock_ixmm_ops()
    monkeypatch.setattr(decode, "_load_ixmm_ops", lambda: mock_ops)
    monkeypatch.setattr(decode.IxmmLLRuntime, "initialize", lambda self, *_a: True)
    monkeypatch.setattr(
        decode.dist,
        "all_gather_object",
        lambda out, vote, **_kw: out.__setitem__(slice(None), [vote] * len(out)),
    )

    spec_128 = decode.IxmmLLShapeSpec(
        local_experts=4,
        ep_size=2,
        hidden_size=512,
        intermediate_size=128,
        top_k=2,
    )
    assert decode.prepare_runtime("cpu", group, spec_128, (4,), tp_group) is None
    mock_ops.shmem_init.assert_not_called()

    spec_256 = decode.IxmmLLShapeSpec(
        local_experts=4,
        ep_size=2,
        hidden_size=512,
        intermediate_size=256,
        top_k=2,
    )
    rt_256 = decode.prepare_runtime("cpu", group, spec_256, (4,), tp_group)
    assert rt_256 is not None
    assert rt_256.spec == spec_256


def test_combine_v1_m_tile_cap_filters_oversized_token_buckets():
    spec = decode.IxmmLLShapeSpec(
        local_experts=64,
        ep_size=16,
        hidden_size=512,
        intermediate_size=256,
        top_k=16,
    )
    cache = decode._IxmmLLGroupCache(ops=_mock_ixmm_ops())
    # tokens=64 -> (16384 + 31 * 64) // 32 == 574 <= 1024; tokens=128 -> 1086 > 1024.
    runtime = decode.IxmmLLRuntime(cache, spec, (4, 64, 128))
    assert runtime.capacities == (4, 64)


def test_initialize_prewarms_combine_v1_per_bucket_before_capture(monkeypatch):
    group = SimpleNamespace(rank_in_group=0, world_size=2, cpu_group=object())
    monkeypatch.setattr(decode.dist, "get_global_rank", lambda _g, r: r)
    monkeypatch.setattr(
        decode.dist, "broadcast_object_list", lambda payload, **_kw: None
    )
    barrier_calls = []
    monkeypatch.setattr(
        decode.dist, "barrier", lambda **_kw: barrier_calls.append("barrier")
    )

    mock_ops = _mock_ixmm_ops()
    combine_snapshots = []

    def record_combine(
        act,
        act_scale,
        w2_weight,
        w2_scale,
        natural,
        routes,
        ids,
        weights,
        out,
        workspace,
    ):
        assert not barrier_calls, "Combine V1 warmup must complete before group barrier"
        combine_snapshots.append(
            (
                tuple(act.shape),
                tuple(w2_weight.shape),
                tuple(w2_scale.shape),
                natural.tolist(),
                bool(torch.all(routes == -1)),
                bool(torch.all(ids == -1)),
                bool(torch.all(weights == 0)),
                tuple(out.shape),
                int(workspace.numel()),
            )
        )

    mock_ops.combine.side_effect = record_combine
    spec = decode.IxmmLLShapeSpec(
        local_experts=2,
        ep_size=2,
        hidden_size=512,
        intermediate_size=256,
        top_k=2,
    )
    cache = decode._IxmmLLGroupCache(ops=mock_ops)
    runtime = decode.IxmmLLRuntime(cache, spec, (2, 4))
    assert runtime.initialize("cpu", group) is True
    assert mock_ops.dispatch_init.call_count == 2
    assert mock_ops.combine.call_count == 2
    assert combine_snapshots == [
        (
            (8, 256),
            (2, 256, 256),
            (2, 512),
            [[0, 0, 0], [0, 0, 1]],
            True,
            True,
            True,
            (2, 512),
            512,
        ),
        (
            (16, 256),
            (2, 256, 256),
            (2, 512),
            [[0, 0, 0], [0, 0, 1]],
            True,
            True,
            True,
            (4, 512),
            512,
        ),
    ]
    assert barrier_calls == ["barrier"]


def _gloo_asymmetric_layer_case(rank: int) -> None:
    ep_group = SimpleNamespace(
        rank_in_group=rank,
        world_size=2,
        ranks=[0, 1],
        cpu_group=dist.group.WORLD,
    )
    tp_group = SimpleNamespace(rank_in_group=0, world_size=1, ranks=[rank])
    mock_ops = _mock_ixmm_ops()
    init_calls = [0]

    def fake_init(self, *_a):
        init_calls[0] += 1
        return True

    with pytest.MonkeyPatch.context() as mp_ctx:
        mp_ctx.setenv("VLLM_ILU_V41_IXMM_LL_DECODE", "1")
        mp_ctx.setenv("VLLM_ILU_DISABLE_DEEPEP", "0")
        mp_ctx.setattr(decode, "_tail_pad_guard_error", lambda: None)
        mp_ctx.setattr(decode, "_load_ixmm_ops", lambda: mock_ops)
        mp_ctx.setattr(decode.IxmmLLRuntime, "initialize", fake_init)
        mp_ctx.setattr(
            "vllm_iluvatar.model_executor.layers.fused_moe.experts.ilu_ixmm_w4a8._load_ixmm_graph_group_gemm",
            lambda: Mock(),
        )
        mp_ctx.setattr(
            "vllm_iluvatar.model_executor.layers.fused_moe.experts.ilu_ixmm_w4a8.ops.moe_group_gemm_swiglu_quant",
            lambda input,
            i8_output=None,
            output_scales=None,
            limit=None,
            *,
            group_layout=None,
            backend=None: (  # noqa: E501
                i8_output,
                output_scales,
            ),
        )

        compute = make_moe_compute(
            MoEComputeConfig(
                hidden=512,
                intermediate=256,
                local_num_experts=2,
                global_num_experts=4,
                activation="silu",
                limit=7.0,
            ),
            MoEComputeSelection("ixmm_w4a8", "NN", "ivcore11"),
        )
        weights = MoEWeights(
            compute.weight_spec,
            torch.zeros((2, 512, 256), dtype=torch.int8),
            torch.ones((2, 1, 512), dtype=torch.float32),
            torch.zeros((2, 256, 256), dtype=torch.int8),
            torch.ones((2, 1, 512), dtype=torch.float32),
        )

        # Layer 0: only rank 1 has an unsupported bias; both must fall back.
        layer0 = SimpleNamespace(
            moe_config=SimpleNamespace(experts_per_token=2),
            w13_bias=torch.zeros(512) if rank == 1 else None,
            w2_bias=None,
        )
        decode.enable_ixmm_ll_decode(layer0, (4,))
        assert (
            decode.maybe_prepare_layer(
                layer0, compute, weights, ep_group=ep_group, tp_group=tp_group
            )
            is None
        )
        assert init_calls[0] == 0

        # Layer 1: identical shape, both ranks valid -> must NOT deadlock!
        layer1 = SimpleNamespace(
            moe_config=SimpleNamespace(experts_per_token=2),
            w13_bias=None,
            w2_bias=None,
        )
        decode.enable_ixmm_ll_decode(layer1, (4,))
        state1 = decode.maybe_prepare_layer(
            layer1, compute, weights, ep_group=ep_group, tp_group=tp_group
        )
        assert state1 is not None
        assert init_calls[0] == 1

        # Layer 2: rank 0 valid, rank 1 invalid -> both fall back on Layer 2
        # without corrupting the cached runtime for Layer 3!
        layer2 = SimpleNamespace(
            moe_config=SimpleNamespace(experts_per_token=2),
            w13_bias=None,
            w2_bias=torch.zeros(512) if rank == 1 else None,
        )
        decode.enable_ixmm_ll_decode(layer2, (4,))
        assert (
            decode.maybe_prepare_layer(
                layer2, compute, weights, ep_group=ep_group, tp_group=tp_group
            )
            is None
        )

        # Layer 3: both valid -> reuses Layer 1's runtime without re-init.
        layer3 = SimpleNamespace(
            moe_config=SimpleNamespace(experts_per_token=2),
            w13_bias=None,
            w2_bias=None,
        )
        decode.enable_ixmm_ll_decode(layer3, (4,))
        state3 = decode.maybe_prepare_layer(
            layer3, compute, weights, ep_group=ep_group, tp_group=tp_group
        )
        assert state3 is not None
        assert state3.runtime is state1.runtime
        assert init_calls[0] == 1


def test_asymmetric_layer_error_across_gloo_ranks_does_not_deadlock(_gloo_worker_pool):
    _gloo_worker_pool.run("asymmetric_layer")


def test_distinct_moe_shapes_share_shmem_without_colliding(monkeypatch):
    group = SimpleNamespace(rank_in_group=0, world_size=8, cpu_group=object())
    tp_group = SimpleNamespace(world_size=1)
    monkeypatch.setenv("VLLM_ILU_V41_IXMM_LL_DECODE", "1")

    mock_ops = _mock_ixmm_ops()
    loader = Mock(return_value=mock_ops)
    monkeypatch.setattr(decode, "_load_ixmm_ops", loader)
    monkeypatch.setattr(decode.IxmmLLRuntime, "initialize", lambda self, *_a: True)

    def gather(output, vote, *, group):
        output[:] = [vote] * len(output)

    monkeypatch.setattr(decode.dist, "all_gather_object", gather)

    target_spec = decode.IxmmLLShapeSpec(
        local_experts=48,
        ep_size=8,
        hidden_size=5120,
        intermediate_size=2304,
        top_k=6,
    )
    draft_spec = decode.IxmmLLShapeSpec(
        local_experts=16,
        ep_size=8,
        hidden_size=4096,
        intermediate_size=1024,
        top_k=4,
    )

    rt_target = decode.prepare_runtime("cpu", group, target_spec, (4, 200), tp_group)
    rt_draft = decode.prepare_runtime("cpu", group, draft_spec, (4,), tp_group)
    assert rt_target is not None and rt_draft is not None
    assert rt_target is not rt_draft
    assert rt_target.capacities == (4,)
    assert rt_target.spec == target_spec
    assert rt_draft.spec == draft_spec
    loader.assert_called_once()


def test_ensure_shmem_broadcasts_uid_or_error_cleanly(monkeypatch):
    group = SimpleNamespace(rank_in_group=0, world_size=2, cpu_group=object())
    monkeypatch.setattr(decode.dist, "get_global_rank", lambda _g, r: r)
    monkeypatch.setattr(
        decode.dist, "broadcast_object_list", lambda payload, **_kw: None
    )

    bad_ops = _mock_ixmm_ops()
    bad_ops.shmem_get_uid.side_effect = RuntimeError("IB port down")
    bad_cache = decode._IxmmLLGroupCache(ops=bad_ops)
    assert bad_cache.ensure_shmem(group) is False
    bad_ops.shmem_init.assert_not_called()

    good_ops = _mock_ixmm_ops()
    good_cache = decode._IxmmLLGroupCache(ops=good_ops)
    assert good_cache.ensure_shmem(group) is True
    assert good_cache.ensure_shmem(group) is True
    good_ops.shmem_init.assert_called_once_with(0, 2, b"x" * 64)


@pytest.mark.parametrize(
    "mode,scatter,tp,expected",
    [
        (CUDAGraphMode.NONE, True, 2, ()),
        (CUDAGraphMode.FULL_DECODE_ONLY, True, 1, (3, 6, 9, 15)),
        (CUDAGraphMode.FULL_DECODE_ONLY, True, 2, (2, 3, 5, 8)),
        (CUDAGraphMode.FULL_DECODE_ONLY, False, 2, (3, 6, 9, 15)),
        (CUDAGraphMode.FULL, True, 2, (1, 2, 4, 7, 12)),
    ],
)
def test_workspace_capacities_follow_capture_config(
    monkeypatch, mode, scatter, tp, expected
):
    config = SimpleNamespace(
        compilation_config=SimpleNamespace(
            cudagraph_mode=mode,
            cudagraph_capture_sizes=[24, 1, 2, 4, 8, 14],
            max_cudagraph_capture_size=24,
        ),
        model_config=SimpleNamespace(enforce_eager=False),
        speculative_config=SimpleNamespace(num_speculative_tokens=2),
        scheduler_config=SimpleNamespace(max_num_seqs=5),
        num_speculative_tokens=2,
    )
    monkeypatch.setattr(ep, "VLLM_ILU_DEEPEP_USE_SCATTER", scatter)
    monkeypatch.setattr(ep, "VLLM_ILU_LL_FUSED_AG_AR", False)
    assert ep.decode_graph_token_capacities(config, tp) == expected


@pytest.mark.parametrize(
    "tokens,expected", [(0, None), (1, 2), (2, 2), (3, 5), (6, None)]
)
def test_capacity_lookup(tokens, expected):
    runtime = object.__new__(decode.IxmmLLRuntime)
    runtime.capacities = (2, 5)
    assert runtime.capacity_for(tokens) == expected


@pytest.mark.parametrize("use_fused_ag_ar", [True, False])
@pytest.mark.parametrize(
    "chunks,rank", [([3, 2], 0), ([3, 2], 1), ([1, 0], 1), ([2, 2], 1), (None, 0)]
)
def test_tp2_routed_and_shared_outputs(monkeypatch, use_fused_ag_ar, chunks, rank):
    rows = sum(chunks) if chunks is not None else 4
    full = torch.arange(1, rows + 1, dtype=torch.float32)[:, None]
    start = sum(chunks[:rank]) if chunks else 0
    hidden = full[start : start + chunks[rank]] if chunks else full
    capacity = 5

    def send(x, ids):
        assert x.shape == (capacity, 1)
        assert torch.all(ids[hidden.shape[0] :] == -1)
        return x

    def tp_join(
        local,
        shared,
        counts,
        out,
        workspace,
        *,
        router_scale,
        shared_scale,
    ):
        assert workspace is runtime.tp_workspace
        assert counts == chunks
        torch.testing.assert_close(local, hidden)
        torch.testing.assert_close(shared, full)
        out.copy_(full * router_scale + shared * shared_scale + 7)

    join = Mock(side_effect=tp_join)
    runtime = SimpleNamespace(
        dispatch_send=send,
        dispatch_recv=Mock(),
        ops=SimpleNamespace(tp_join=join),
        tp_workspace=object() if use_fused_ag_ar else None,
    )
    dummy_weights = MoEWeights(
        MoEWeightSpec("ixmm_w4a8_nn", "NN", torch.int8),
        torch.ones(1, dtype=torch.int8),
        torch.ones(1),
        torch.ones(1, dtype=torch.int8),
        torch.ones(1),
    )
    state = decode.IxmmLLLayerState(
        runtime=runtime,  # type: ignore[arg-type]
        compute=SimpleNamespace(),  # type: ignore[arg-type]
        weights=dummy_weights,
    )
    group = Mock(world_size=2, rank_in_group=rank, device_communicator=None)

    def gather(local, dim=0):
        max_chunk = max(chunks)
        shards = [
            torch.nn.functional.pad(shard, (0, 0, 0, max_chunk - n))
            for shard, n in zip((full * 2).split(chunks), chunks, strict=True)
        ]
        torch.testing.assert_close(local[: chunks[rank]], shards[rank][: chunks[rank]])
        return torch.cat(shards, dim=dim)

    group.all_gather.side_effect = gather
    group.all_reduce.side_effect = lambda x: x + 7

    def experts(x, layer_state, ids, weights):
        assert layer_state is state
        assert torch.all(weights[hidden.shape[0] :] == 0)
        return x.clone()

    monkeypatch.setattr(decode, "run_routed_experts", experts)
    actual = decode.forward(
        state,
        capacity,
        hidden,
        torch.zeros_like(hidden),
        torch.ones_like(hidden),
        lambda x: x,
        full,
        2.0,
        chunks,
        group,
        use_fused_ag_ar=use_fused_ag_ar,
    )
    torch.testing.assert_close(actual, full * 3 + 7)
    expect_fused = chunks is not None and use_fused_ag_ar
    assert join.call_count == int(expect_fused)
    assert group.all_gather.call_count == int(
        chunks is not None and not use_fused_ag_ar
    )
    assert group.all_reduce.call_count == int(not expect_fused)


@pytest.mark.parametrize(
    "ep_rank,tp_ranks,valid",
    [(8, [8, 9], True), (9, [8, 9], True), (8, [9, 8], False), (8, [8, 10], False)],
)
def test_tp_workspace_uses_ep_order_and_max_total_rows(
    monkeypatch, ep_rank, tp_ranks, valid
):
    ep_group = SimpleNamespace(rank_in_group=ep_rank, ranks=list(range(16)))
    tp_group = SimpleNamespace(world_size=2, ranks=tp_ranks)
    monkeypatch.setenv("VLLM_ILU_DISABLE_DEEPEP", "1")
    monkeypatch.setenv("VLLM_ILU_LL_FUSED_AG_AR", "1")
    monkeypatch.delenv(decode._WORLD_PAIRS_ENV, raising=False)

    runtime = object.__new__(decode.IxmmLLRuntime)
    runtime.spec = _valid_spec()
    runtime.capacities = (3, 5)
    runtime.tp_workspace_bytes = 0
    runtime.ops = _mock_ixmm_ops()

    if valid:
        runtime.plan_tp_join(ep_group, tp_group)
        assert runtime.tp_workspace_bytes == 4096
        runtime.ops.tp_join_workspace_size.assert_called_once_with(10, 5120, 2, True)
    else:
        with pytest.raises(ValueError, match="contiguous TP groups"):
            runtime.plan_tp_join(ep_group, tp_group)


@pytest.mark.parametrize(
    ("format_id", "multiplier", "expected"),
    [
        ("ixinfer_w4a8_nn_v2", 18, True),
        ("ixmm_w4a8_nn", 1, True),
        ("ixinfer_w4a8_tn_v2", 18, False),
        ("ixmm_fp4fp8", 1, False),
    ],
)
def test_weight_binding_does_not_enter_ep_collectives(
    monkeypatch, format_id, multiplier, expected
):
    from vllm_iluvatar.model_executor.layers.quantization.common import (
        moe_compute_binding,
    )

    calls = []
    monkeypatch.setattr(
        decode,
        "maybe_prepare_layer",
        lambda layer, compute, weights: calls.append(
            (layer, compute, weights.spec.format_id, weights.spec.code_multiplier)
        ),
    )

    class DummyMethod(moe_compute_binding.MoEComputeBindingMixin):
        compute_source = "dummy"

        def __init__(self):
            self._compute = None
            self._runtime_weights = None
            self.selection = SimpleNamespace(name="ixinfer_w4a8")

    spec = MoEWeightSpec(format_id, "NN", torch.int8, code_multiplier=multiplier)
    weights = MoEWeights(
        spec,
        torch.zeros((2, 256, 128), dtype=torch.int8),
        torch.ones((2, 1, 256), dtype=torch.float32),
        torch.zeros((2, 128, 128), dtype=torch.int8),
        torch.ones((2, 1, 256), dtype=torch.float32),
    )
    compute = SimpleNamespace(
        weight_spec=spec,
        validate_weights=lambda _w: None,
    )
    monkeypatch.setattr(
        "vllm_iluvatar.model_executor.layers.fused_moe.experts.ilu_compute_backend.make_moe_compute",
        lambda *_a: compute,
    )
    method = DummyMethod()
    monkeypatch.setattr(method, "_compute_config", lambda _layer: object())
    monkeypatch.setattr(method, "_select_compute", lambda: method.selection)

    layer = SimpleNamespace()
    method._bind_compute(layer, weights=weights)
    assert not calls
    assert method._runtime_weights is weights


def test_w4a8_compute_backend_owns_scales_fc1_and_swiglu_quant(monkeypatch):
    ep_group = SimpleNamespace(rank_in_group=0, world_size=8, cpu_group=object())
    tp_group = SimpleNamespace(world_size=1)
    monkeypatch.setenv("VLLM_ILU_V41_IXMM_LL_DECODE", "1")
    mock_ops = _mock_ixmm_ops()
    monkeypatch.setattr(decode, "_load_ixmm_ops", lambda: mock_ops)
    monkeypatch.setattr(decode.IxmmLLRuntime, "initialize", lambda self, *_a: True)
    monkeypatch.setattr(
        decode.dist,
        "all_gather_object",
        lambda out, vote, **_kw: out.__setitem__(slice(None), [vote] * len(out)),
    )

    fc1_mock = Mock()
    swiglu_calls = []

    def fake_swiglu(
        input,
        i8_output=None,
        output_scales=None,
        limit=None,
        *,
        group_layout=None,
        backend=None,
    ):
        swiglu_calls.append(
            (input, i8_output, output_scales, limit, group_layout, backend)
        )
        return i8_output, output_scales

    monkeypatch.setattr(
        "vllm_iluvatar.model_executor.layers.fused_moe.experts.ilu_ixmm_w4a8._load_ixmm_graph_group_gemm",
        lambda: fc1_mock,
    )
    monkeypatch.setattr(
        "vllm_iluvatar.model_executor.layers.fused_moe.experts.ilu_ixmm_w4a8._load_ixmm_swiglu_quant",
        lambda: None,
    )
    monkeypatch.setattr(
        "vllm_iluvatar.model_executor.layers.fused_moe.experts.ilu_ixmm_w4a8.ops.moe_group_gemm_swiglu_quant",
        fake_swiglu,
    )

    compute = make_moe_compute(
        MoEComputeConfig(
            hidden=512,
            intermediate=256,
            local_num_experts=2,
            global_num_experts=16,
            activation="silu",
            limit=7.0,
        ),
        MoEComputeSelection("ixinfer_w4a8", "NN", "ivcore11"),
    )
    weights = MoEWeights(
        compute.weight_spec,
        torch.zeros((2, 512, 256), dtype=torch.int8),
        torch.full((2, 1, 512), 0.5, dtype=torch.float32),
        torch.zeros((2, 256, 256), dtype=torch.int8),
        torch.full((2, 1, 512), 0.25, dtype=torch.float32),
    )
    layer = SimpleNamespace(
        moe_config=SimpleNamespace(experts_per_token=6),
        w13_bias=None,
        w2_bias=None,
    )
    decode.enable_ixmm_ll_decode(layer, (4,))
    state = decode.maybe_prepare_layer(
        layer, compute, weights, ep_group=ep_group, tp_group=tp_group
    )
    assert state is not None
    assert state.compute is compute
    assert state.weights.spec.format_id == "ixmm_w4a8_nn"
    torch.testing.assert_close(
        state.weights.w13_weight_scale, torch.full((2, 512), 9.0)
    )
    torch.testing.assert_close(state.weights.w2_weight_scale, torch.full((2, 512), 4.5))

    buf = decode.IxmmLLShapeBuffers(
        dispatch=torch.zeros(8, dtype=torch.int8),
        combine=torch.zeros(8, dtype=torch.int8),
        scale=torch.zeros(4, dtype=torch.float32),
        recv=torch.zeros((8, 512), dtype=torch.int8),
        recv_scale=torch.ones(8, dtype=torch.float32),
        natural=torch.tensor([[0, 2, 0], [2, 4, 1]], dtype=torch.int32),
        hot=torch.tensor([[2, 4, 1], [0, 2, 0]], dtype=torch.int32),
        routes=torch.full((8,), -1, dtype=torch.int32),
        fc1=torch.zeros((8, 512), dtype=torch.bfloat16),
        act=torch.zeros((8, 256), dtype=torch.int8),
        act_scale=torch.zeros(8, dtype=torch.float32),
        out=torch.zeros((4, 512), dtype=torch.bfloat16),
    )
    ids = torch.zeros((4, 6), dtype=torch.int32)
    topk_weights = torch.ones((4, 6), dtype=torch.float32)
    out = decode.run_routed_experts(buf, state, ids, topk_weights)
    assert out is buf.out
    fc1_mock.assert_called_once_with(
        buf.recv,
        state.weights.w13_weight,
        buf.recv_scale,
        state.weights.w13_weight_scale,
        buf.hot,
        buf.fc1,
        backend="cpp",
    )
    assert swiglu_calls == [
        (buf.fc1, buf.act, buf.act_scale, 7.0, buf.hot, "ixformer_native")
    ]
    mock_ops.combine.assert_called_once_with(
        buf.act,
        buf.act_scale,
        state.weights.w2_weight,
        state.weights.w2_weight_scale,
        buf.hot,
        buf.routes,
        ids,
        topk_weights,
        buf.out,
        buf.combine,
    )

    # Unsupported activation or NN/v1 per-row divisor backend degrades cleanly.
    bad_compute = make_moe_compute(
        MoEComputeConfig(
            hidden=512,
            intermediate=256,
            local_num_experts=2,
            global_num_experts=16,
            activation="swiglustep",
            limit=7.0,
        ),
        MoEComputeSelection("ixmm_w4a8", "NN", "ivcore11"),
    )
    bad_layer = SimpleNamespace(
        moe_config=SimpleNamespace(experts_per_token=6),
        w13_bias=None,
        w2_bias=None,
    )
    decode.enable_ixmm_ll_decode(bad_layer, (4,))
    assert (
        decode.maybe_prepare_layer(
            bad_layer,
            bad_compute,
            MoEWeights(
                bad_compute.weight_spec,
                weights.w13_weight,
                weights.w13_weight_scale,
                weights.w2_weight,
                weights.w2_weight_scale,
            ),
            ep_group=ep_group,
            tp_group=tp_group,
        )
        is None
    )

    nn_v1 = make_moe_compute(
        MoEComputeConfig(
            hidden=512,
            intermediate=256,
            local_num_experts=2,
            global_num_experts=16,
            activation="silu",
            limit=7.0,
        ),
        MoEComputeSelection("ixinfer_w4a8_nn_v1", "NN", "ivcore11"),
    )
    v1_layer = SimpleNamespace(
        moe_config=SimpleNamespace(experts_per_token=6),
        w13_bias=None,
        w2_bias=None,
    )
    decode.enable_ixmm_ll_decode(v1_layer, (4,))
    assert (
        decode.maybe_prepare_layer(
            v1_layer,
            nn_v1,
            MoEWeights(
                nn_v1.weight_spec,
                weights.w13_weight,
                weights.w13_weight_scale,
                weights.w2_weight,
                weights.w2_weight_scale,
            ),
            ep_group=ep_group,
            tp_group=tp_group,
        )
        is None
    )


def _gloo_missing_swiglu_symbol_case(rank: int) -> None:
    import vllm_iluvatar.model_executor.layers.fused_moe.experts.ilu_ixmm_w4a8 as w4a8_mod

    ep_group = SimpleNamespace(
        rank_in_group=rank,
        world_size=2,
        ranks=[0, 1],
        cpu_group=dist.group.WORLD,
    )
    tp_group = SimpleNamespace(rank_in_group=0, world_size=1, ranks=[rank])
    mock_ops = _mock_ixmm_ops()

    def valid_swiglu(
        input,
        i8_output=None,
        output_scales=None,
        limit=None,
        *,
        group_layout=None,
        backend=None,
    ):
        return i8_output, output_scales

    compute = make_moe_compute(
        MoEComputeConfig(
            hidden=512,
            intermediate=256,
            local_num_experts=2,
            global_num_experts=4,
            activation="silu",
            limit=7.0,
        ),
        MoEComputeSelection("ixmm_w4a8", "NN", "ivcore11"),
    )
    weights = MoEWeights(
        compute.weight_spec,
        torch.zeros((2, 512, 256), dtype=torch.int8),
        torch.ones((2, 1, 512), dtype=torch.float32),
        torch.zeros((2, 256, 256), dtype=torch.int8),
        torch.ones((2, 1, 512), dtype=torch.float32),
    )

    with pytest.MonkeyPatch.context() as mp_ctx:
        mp_ctx.setenv("VLLM_ILU_V41_IXMM_LL_DECODE", "1")
        mp_ctx.setenv("VLLM_ILU_DISABLE_DEEPEP", "0")
        mp_ctx.setattr(decode, "_tail_pad_guard_error", lambda: None)
        mp_ctx.setattr(decode, "_load_ixmm_ops", lambda: mock_ops)
        mp_ctx.setattr(decode.IxmmLLRuntime, "initialize", lambda self, *_a: True)
        mp_ctx.setattr(w4a8_mod, "_load_ixmm_graph_group_gemm", lambda: Mock())
        mp_ctx.setattr(w4a8_mod, "_load_ixmm_swiglu_quant", lambda: None)

        # Case 1: only rank 1 lacks ops.moe_group_gemm_swiglu_quant (AttributeError).
        if rank == 1:
            mp_ctx.delattr(w4a8_mod.ops, "moe_group_gemm_swiglu_quant", raising=False)
        else:
            mp_ctx.setattr(w4a8_mod.ops, "moe_group_gemm_swiglu_quant", valid_swiglu)
        layer0 = SimpleNamespace(
            moe_config=SimpleNamespace(experts_per_token=2),
            w13_bias=None,
            w2_bias=None,
        )
        decode.enable_ixmm_ll_decode(layer0, (4,))
        assert (
            decode.maybe_prepare_layer(
                layer0, compute, weights, ep_group=ep_group, tp_group=tp_group
            )
            is None
        )

        # Case 2: rank 1 has a non-callable / uninspectable attribute (TypeError).
        if rank == 1:
            mp_ctx.setattr(
                w4a8_mod.ops, "moe_group_gemm_swiglu_quant", object(), raising=False
            )
        layer1 = SimpleNamespace(
            moe_config=SimpleNamespace(experts_per_token=2),
            w13_bias=None,
            w2_bias=None,
        )
        decode.enable_ixmm_ll_decode(layer1, (4,))
        assert (
            decode.maybe_prepare_layer(
                layer1, compute, weights, ep_group=ep_group, tp_group=tp_group
            )
            is None
        )

        # Case 3: both ranks have the symbol -> collective recovers and binds.
        mp_ctx.setattr(
            w4a8_mod.ops, "moe_group_gemm_swiglu_quant", valid_swiglu, raising=False
        )
        layer2 = SimpleNamespace(
            moe_config=SimpleNamespace(experts_per_token=2),
            w13_bias=None,
            w2_bias=None,
        )
        decode.enable_ixmm_ll_decode(layer2, (4,))
        assert (
            decode.maybe_prepare_layer(
                layer2, compute, weights, ep_group=ep_group, tp_group=tp_group
            )
            is not None
        )


def test_missing_swiglu_symbol_on_one_gloo_rank_votes_cleanly(_gloo_worker_pool):
    _gloo_worker_pool.run("missing_swiglu_symbol")


def _gloo_disabled_switch_case(rank: int, rank1_enabled: bool) -> None:
    ep_group = SimpleNamespace(
        rank_in_group=rank,
        world_size=2,
        ranks=[0, 1],
        cpu_group=dist.group.WORLD,
    )
    tp_group = SimpleNamespace(rank_in_group=0, world_size=1, ranks=[rank])
    gather_calls = [0]
    real_all_gather = dist.all_gather_object

    def counted_gather(*args, **kwargs):
        gather_calls[0] += 1
        return real_all_gather(*args, **kwargs)

    compute = make_moe_compute(
        MoEComputeConfig(
            hidden=512,
            intermediate=256,
            local_num_experts=2,
            global_num_experts=4,
            activation="silu",
            limit=7.0,
        ),
        MoEComputeSelection("ixinfer_w4a8", "NN", "ivcore11"),
    )
    assert compute.weight_spec.code_multiplier == 18
    weights = MoEWeights(
        compute.weight_spec,
        torch.zeros((2, 512, 256), dtype=torch.int8),
        torch.full((2, 1, 512), 0.5, dtype=torch.float32),
        torch.zeros((2, 256, 256), dtype=torch.int8),
        torch.full((2, 1, 512), 0.25, dtype=torch.float32),
    )

    with pytest.MonkeyPatch.context() as mp_ctx:
        mp_ctx.setenv(
            "VLLM_ILU_V41_IXMM_LL_DECODE",
            "1" if (rank == 1 and rank1_enabled) else "0",
        )
        mp_ctx.setenv("VLLM_ILU_DISABLE_DEEPEP", "0")
        mp_ctx.setattr(decode, "_tail_pad_guard_error", lambda: None)
        mp_ctx.setattr(decode.dist, "all_gather_object", counted_gather)
        mp_ctx.setattr(decode, "_load_ixmm_ops", _mock_ixmm_ops)
        mp_ctx.setattr(
            "vllm_iluvatar.model_executor.layers.fused_moe.experts.ilu_ixmm_w4a8._load_ixmm_graph_group_gemm",
            lambda: Mock(),
        )
        mp_ctx.setattr(
            "vllm_iluvatar.model_executor.layers.fused_moe.experts.ilu_ixmm_w4a8.ops.moe_group_gemm_swiglu_quant",
            lambda input,
            i8_output=None,
            output_scales=None,
            limit=None,
            *,
            group_layout=None,
            backend=None: (
                i8_output,
                output_scales,
            ),
        )
        prep_spy = Mock(wraps=compute.prepare_ixmm_nn_weights)
        support_spy = Mock(wraps=compute.ixmm_nn_support_error)
        mp_ctx.setattr(compute, "prepare_ixmm_nn_weights", prep_spy)
        mp_ctx.setattr(compute, "ixmm_nn_support_error", support_spy)

        for _ in range(3):
            layer = SimpleNamespace(
                moe_config=SimpleNamespace(experts_per_token=2),
                w13_bias=None,
                w2_bias=None,
            )
            decode.enable_ixmm_ll_decode(layer, (4,))
            assert (
                decode.maybe_prepare_layer(
                    layer, compute, weights, ep_group=ep_group, tp_group=tp_group
                )
                is None
            )

        # Across 3 eligible layers, the EP group confirms the disabled switch
        # in a single collective; disabled ranks never scale W4A8 weights.
        assert gather_calls[0] == 1
        if not rank1_enabled or rank == 0:
            assert prep_spy.call_count == 0
            assert support_spy.call_count == 0
        else:
            # Layer 0 prepares once locally before voting; Layers 1..2 skip.
            assert prep_spy.call_count == 1
            assert support_spy.call_count == 2


@pytest.mark.parametrize("rank1_enabled", [False, True])
def test_disabled_switch_confirms_once_per_ep_group_without_weight_prep(
    _gloo_worker_pool, rank1_enabled
):
    _gloo_worker_pool.run("disabled_switch", rank1_enabled=rank1_enabled)


def test_ep_group_destroy_releases_views_and_frees_shmem_in_consistent_order(
    monkeypatch,
):
    events: list[tuple[str, int | None]] = []
    cpu_group_alive = [True]

    def orig_destroy():
        cpu_group_alive[0] = False
        events.append(("orig_destroy", None))

    ep_group = SimpleNamespace(
        rank_in_group=0,
        world_size=2,
        ranks=[0, 1],
        cpu_group=object(),
        destroy=orig_destroy,
    )
    tp_group = SimpleNamespace(rank_in_group=0, world_size=2, ranks=[0, 1])

    monkeypatch.setenv("VLLM_ILU_V41_IXMM_LL_DECODE", "1")
    monkeypatch.setenv("VLLM_ILU_DISABLE_DEEPEP", "1")
    monkeypatch.setenv("VLLM_ILU_LL_FUSED_AG_AR", "1")
    monkeypatch.setattr(decode.dist, "is_initialized", lambda: True)
    monkeypatch.setattr(decode.dist, "get_global_rank", lambda _g, r: r)
    monkeypatch.setattr(
        decode.dist, "broadcast_object_list", lambda payload, **_kw: None
    )
    monkeypatch.setattr(
        decode.dist,
        "all_gather_object",
        lambda out, vote, **_kw: out.__setitem__(slice(None), [vote] * len(out)),
    )

    def checked_barrier(**_kw):
        assert cpu_group_alive[0], "SHMEM cleanup barrier must run before group destroy"
        events.append(("barrier", None))

    monkeypatch.setattr(decode.dist, "barrier", checked_barrier)

    mock_ops = _mock_ixmm_ops()

    def record_free(ptr: int) -> None:
        assert cpu_group_alive[0], "shmem_free must run before EP group destroy"
        events.append(("shmem_free", int(ptr)))

    mock_ops.shmem_free.side_effect = record_free
    monkeypatch.setattr(decode, "_load_ixmm_ops", lambda: mock_ops)
    monkeypatch.setattr(
        "vllm_iluvatar.model_executor.layers.fused_moe.experts.ilu_ixmm_w4a8._load_ixmm_graph_group_gemm",
        lambda: Mock(),
    )
    monkeypatch.setattr(
        "vllm_iluvatar.model_executor.layers.fused_moe.experts.ilu_ixmm_w4a8.ops.moe_group_gemm_swiglu_quant",
        lambda input,
        i8_output=None,
        output_scales=None,
        limit=None,
        *,
        group_layout=None,
        backend=None: (
            i8_output,
            output_scales,
        ),
    )

    compute = make_moe_compute(
        MoEComputeConfig(
            hidden=512,
            intermediate=256,
            local_num_experts=2,
            global_num_experts=4,
            activation="silu",
            limit=7.0,
        ),
        MoEComputeSelection("ixmm_w4a8", "NN", "ivcore11"),
    )
    weights = MoEWeights(
        compute.weight_spec,
        torch.zeros((2, 512, 256), dtype=torch.int8),
        torch.ones((2, 1, 512), dtype=torch.float32),
        torch.zeros((2, 256, 256), dtype=torch.int8),
        torch.ones((2, 1, 512), dtype=torch.float32),
    )
    layer = SimpleNamespace(
        moe_config=SimpleNamespace(experts_per_token=2),
        w13_bias=None,
        w2_bias=None,
    )
    decode.enable_ixmm_ll_decode(layer, (2, 4))
    state = decode.maybe_prepare_layer(
        layer, compute, weights, ep_group=ep_group, tp_group=tp_group
    )
    assert state is not None
    runtime = state.runtime
    cache = getattr(ep_group, decode._GROUP_CACHE_ATTR)
    allocated = list(cache.allocated_ptrs)
    assert len(allocated) == 3  # buckets 2, 4 + fused TP workspace
    assert runtime.tp_workspace is not None
    assert set(runtime.buffers) == {2, 4}

    events.clear()
    ep_group.destroy()

    assert runtime.buffers == {}
    assert runtime.tp_workspace is None
    assert runtime.capacity_for(2) is None
    assert decode.get_layer_state(layer) is None
    assert events == [
        ("barrier", None),
        *(("shmem_free", ptr) for ptr in reversed(allocated)),
        ("barrier", None),
        ("orig_destroy", None),
    ]

    # Second destroy call is an idempotent no-op on SHMEM allocations.
    cpu_group_alive[0] = True
    events.clear()
    ep_group.destroy()
    assert events == [("orig_destroy", None)]


def _gloo_weight_prep_failure_case(rank: int) -> None:
    ep_group = SimpleNamespace(
        rank_in_group=rank,
        world_size=2,
        ranks=[0, 1],
        cpu_group=dist.group.WORLD,
    )
    tp_group = SimpleNamespace(rank_in_group=0, world_size=1, ranks=[rank])
    mock_ops = _mock_ixmm_ops()

    compute = make_moe_compute(
        MoEComputeConfig(
            hidden=512,
            intermediate=256,
            local_num_experts=2,
            global_num_experts=4,
            activation="silu",
            limit=7.0,
        ),
        MoEComputeSelection("ixinfer_w4a8", "NN", "ivcore11"),
    )
    weights = MoEWeights(
        compute.weight_spec,
        torch.zeros((2, 512, 256), dtype=torch.int8),
        torch.full((2, 1, 512), 0.5, dtype=torch.float32),
        torch.zeros((2, 256, 256), dtype=torch.int8),
        torch.full((2, 1, 512), 0.25, dtype=torch.float32),
    )
    real_prep = compute.prepare_ixmm_nn_weights

    with pytest.MonkeyPatch.context() as mp_ctx:
        mp_ctx.setenv("VLLM_ILU_V41_IXMM_LL_DECODE", "1")
        mp_ctx.setenv("VLLM_ILU_DISABLE_DEEPEP", "0")
        mp_ctx.setattr(decode, "_tail_pad_guard_error", lambda: None)
        mp_ctx.setattr(decode, "_load_ixmm_ops", lambda: mock_ops)
        mp_ctx.setattr(
            "vllm_iluvatar.model_executor.layers.fused_moe.experts.ilu_ixmm_w4a8._load_ixmm_graph_group_gemm",
            lambda: Mock(),
        )
        mp_ctx.setattr(
            "vllm_iluvatar.model_executor.layers.fused_moe.experts.ilu_ixmm_w4a8.ops.moe_group_gemm_swiglu_quant",
            lambda input,
            i8_output=None,
            output_scales=None,
            limit=None,
            *,
            group_layout=None,
            backend=None: (
                i8_output,
                output_scales,
            ),
        )

        # Layer 0 (cached is None): rank 1 raises OutOfMemoryError during
        # local W4A8 scale preparation. Rank 0 must NOT enter initialize() /
        # ensure_shmem() broadcast_object_list and both ranks must fall back.
        if rank == 1:

            def fail_oom(_w):
                raise torch.OutOfMemoryError("simulated W4A8 scale OOM on rank 1")

            mp_ctx.setattr(compute, "prepare_ixmm_nn_weights", fail_oom)

        layer0 = SimpleNamespace(
            moe_config=SimpleNamespace(experts_per_token=2),
            w13_bias=None,
            w2_bias=None,
        )
        decode.enable_ixmm_ll_decode(layer0, (4,))
        assert (
            decode.maybe_prepare_layer(
                layer0, compute, weights, ep_group=ep_group, tp_group=tp_group
            )
            is None
        )
        mock_ops.shmem_get_uid.assert_not_called()
        mock_ops.shmem_init.assert_not_called()
        if rank == 0:
            cache = getattr(ep_group, decode._GROUP_CACHE_ATTR)
            assert (
                "rank 1: OutOfMemoryError: simulated W4A8 scale OOM on rank 1"
                in cache.warned_problems
            )

        # Layer 1: rank 1 recovers -> both ranks initialize SHMEM and bind.
        mp_ctx.setattr(compute, "prepare_ixmm_nn_weights", real_prep)
        layer1 = SimpleNamespace(
            moe_config=SimpleNamespace(experts_per_token=2),
            w13_bias=None,
            w2_bias=None,
        )
        decode.enable_ixmm_ll_decode(layer1, (4,))
        state1 = decode.maybe_prepare_layer(
            layer1, compute, weights, ep_group=ep_group, tp_group=tp_group
        )
        assert state1 is not None
        mock_ops.shmem_init.assert_called_once()

        # Layer 2 (cached is not None): rank 1 hits OutOfMemoryError again ->
        # both ranks still vote before binding and consistently return None.
        if rank == 1:

            def fail_oom_cached(_w):
                raise torch.OutOfMemoryError("simulated cached-layer OOM on rank 1")

            mp_ctx.setattr(compute, "prepare_ixmm_nn_weights", fail_oom_cached)

        layer2 = SimpleNamespace(
            moe_config=SimpleNamespace(experts_per_token=2),
            w13_bias=None,
            w2_bias=None,
        )
        decode.enable_ixmm_ll_decode(layer2, (4,))
        assert (
            decode.maybe_prepare_layer(
                layer2, compute, weights, ep_group=ep_group, tp_group=tp_group
            )
            is None
        )
        assert decode.get_layer_state(layer2) is None
        if rank == 0:
            cache = getattr(ep_group, decode._GROUP_CACHE_ATTR)
            assert (
                "rank 1: OutOfMemoryError: simulated cached-layer OOM on rank 1"
                in cache.warned_problems
            )


def test_weight_prep_oom_on_one_gloo_rank_falls_back_without_deadlock(
    _gloo_worker_pool,
):
    _gloo_worker_pool.run("weight_prep_failure")


def _gloo_local_workspace_oom_case(rank: int) -> None:
    ep_group = SimpleNamespace(
        rank_in_group=rank,
        world_size=2,
        ranks=[0, 1],
        cpu_group=dist.group.WORLD,
    )
    tp_group = SimpleNamespace(rank_in_group=0, world_size=1, ranks=[rank])
    mock_ops = _mock_ixmm_ops()
    next_addr = [0x200000]

    def collective_shmem_alloc(size: int) -> int:
        # Real ixmm.comm.shmem_alloc is collective across all PEs: if only
        # rank 0 enters, this barrier times out just like NVSHMEM would.
        dist.barrier(group=dist.group.WORLD)
        addr = next_addr[0]
        next_addr[0] += max(int(size), 4096)
        return addr

    mock_ops.shmem_alloc.side_effect = collective_shmem_alloc

    compute = make_moe_compute(
        MoEComputeConfig(
            hidden=512,
            intermediate=256,
            local_num_experts=2,
            global_num_experts=4,
            activation="silu",
            limit=7.0,
        ),
        MoEComputeSelection("ixmm_w4a8", "NN", "ivcore11"),
    )
    weights = MoEWeights(
        compute.weight_spec,
        torch.zeros((2, 512, 256), dtype=torch.int8),
        torch.ones((2, 1, 512), dtype=torch.float32),
        torch.zeros((2, 256, 256), dtype=torch.int8),
        torch.ones((2, 1, 512), dtype=torch.float32),
    )
    real_empty = torch.empty

    with pytest.MonkeyPatch.context() as mp_ctx:
        mp_ctx.setenv("VLLM_ILU_V41_IXMM_LL_DECODE", "1")
        mp_ctx.setenv("VLLM_ILU_DISABLE_DEEPEP", "0")
        mp_ctx.setattr(decode, "_tail_pad_guard_error", lambda: None)
        mp_ctx.setattr(decode, "_load_ixmm_ops", lambda: mock_ops)
        mp_ctx.setattr(
            "vllm_iluvatar.model_executor.layers.fused_moe.experts.ilu_ixmm_w4a8._load_ixmm_graph_group_gemm",
            lambda: Mock(),
        )
        mp_ctx.setattr(
            "vllm_iluvatar.model_executor.layers.fused_moe.experts.ilu_ixmm_w4a8.ops.moe_group_gemm_swiglu_quant",
            lambda input,
            i8_output=None,
            output_scales=None,
            limit=None,
            *,
            group_layout=None,
            backend=None: (
                i8_output,
                output_scales,
            ),
        )

        # 1) Inject OOM on rank 1 at the FC1 buffer allocation (16, 512).
        if rank == 1:

            def fail_fc1_empty(size, *args, **kwargs):
                if isinstance(size, tuple) and size == (16, 512):
                    raise torch.OutOfMemoryError("simulated FC1 OOM on rank 1")
                return real_empty(size, *args, **kwargs)

            mp_ctx.setattr(decode.torch, "empty", fail_fc1_empty)

        layer0 = SimpleNamespace(
            moe_config=SimpleNamespace(experts_per_token=2),
            w13_bias=None,
            w2_bias=None,
        )
        decode.enable_ixmm_ll_decode(layer0, (2, 4))
        assert (
            decode.maybe_prepare_layer(
                layer0, compute, weights, ep_group=ep_group, tp_group=tp_group
            )
            is None
        )
        mock_ops.shmem_get_uid.assert_not_called()
        mock_ops.shmem_init.assert_not_called()
        mock_ops.shmem_alloc.assert_not_called()
        if rank == 0:
            cache = getattr(ep_group, decode._GROUP_CACHE_ATTR)
            assert (
                "rank 1: OutOfMemoryError: simulated FC1 OOM on rank 1"
                in cache.warned_problems
            )

        # 2) Inject OOM on rank 1 at per-bucket output allocation (4, 512)
        #    when calling IxmmLLRuntime.initialize() directly.
        if rank == 1:

            def fail_bucket_out_empty(size, *args, **kwargs):
                if isinstance(size, tuple) and size == (4, 512):
                    raise torch.OutOfMemoryError("simulated bucket out OOM on rank 1")
                return real_empty(size, *args, **kwargs)

            mp_ctx.setattr(decode.torch, "empty", fail_bucket_out_empty)

        cache = getattr(ep_group, decode._GROUP_CACHE_ATTR)
        direct_rt = decode.IxmmLLRuntime(
            cache,
            decode.IxmmLLShapeSpec(
                local_experts=2,
                ep_size=2,
                hidden_size=512,
                intermediate_size=256,
                top_k=2,
            ),
            (2, 4),
        )
        assert direct_rt.initialize("cpu", ep_group) is False
        mock_ops.shmem_alloc.assert_not_called()

        # 3) Once local memory pressure clears, SHMEM was never poisoned so
        #    subsequent initialization enters collective shmem_alloc cleanly.
        mp_ctx.setattr(decode.torch, "empty", real_empty)
        layer1 = SimpleNamespace(
            moe_config=SimpleNamespace(experts_per_token=2),
            w13_bias=None,
            w2_bias=None,
        )
        decode.enable_ixmm_ll_decode(layer1, (2, 4))
        state1 = decode.maybe_prepare_layer(
            layer1, compute, weights, ep_group=ep_group, tp_group=tp_group
        )
        assert state1 is not None
        assert mock_ops.shmem_alloc.call_count == 2


def test_local_workspace_oom_on_one_gloo_rank_skips_shmem_alloc(_gloo_worker_pool):
    _gloo_worker_pool.run("local_workspace_oom")


_GLOO_CASES = {
    "asymmetric_layer": _gloo_asymmetric_layer_case,
    "missing_swiglu_symbol": _gloo_missing_swiglu_symbol_case,
    "disabled_switch": _gloo_disabled_switch_case,
    "weight_prep_failure": _gloo_weight_prep_failure_case,
    "local_workspace_oom": _gloo_local_workspace_oom_case,
}


def _gloo_pool_worker(rank: int, port: int, cmd_queue, res_queue) -> None:
    store = dist.TCPStore(
        host_name="127.0.0.1",
        port=port,
        world_size=2,
        is_master=(rank == 0),
        timeout=datetime.timedelta(seconds=20),
    )
    dist.init_process_group(
        backend="gloo",
        store=store,
        rank=rank,
        world_size=2,
        timeout=datetime.timedelta(seconds=20),
    )
    try:
        while True:
            item = cmd_queue.get()
            if item is None:
                break
            case_name, kwargs = item
            err = None
            try:
                _GLOO_CASES[case_name](rank, **kwargs)
            except BaseException:
                err = traceback.format_exc()
            dist.barrier()
            res_queue.put((rank, err))
    finally:
        dist.destroy_process_group()


class _GlooWorkerPool:
    def __init__(self) -> None:
        self._start()

    def _start(self) -> None:
        ctx = mp.get_context("spawn")
        self._cmd_queues = [ctx.Queue(), ctx.Queue()]
        self._res_queue = ctx.Queue()
        port = _free_tcp_port()
        self._procs = [
            ctx.Process(
                target=_gloo_pool_worker,
                args=(rank, port, self._cmd_queues[rank], self._res_queue),
            )
            for rank in (0, 1)
        ]
        for proc in self._procs:
            proc.start()

    def run(self, case_name: str, **kwargs) -> None:
        if any(not p.is_alive() for p in self._procs):
            self.close(force=True)
            self._start()
        for cmd_q in self._cmd_queues:
            cmd_q.put((case_name, kwargs))
        results: dict[int, str | None] = {}
        try:
            for _ in range(2):
                rank, err = self._res_queue.get(timeout=60)
                results[rank] = err
        except queue.Empty:
            self.close(force=True)
            pytest.fail(f"Gloo worker pool timed out during {case_name}")
        for rank in (0, 1):
            err = results.get(rank)
            assert err is None, f"rank {rank} failed in {case_name}:\n{err}"

    def close(self, *, force: bool = False) -> None:
        if not force:
            for cmd_q in self._cmd_queues:
                with contextlib.suppress(Exception):
                    cmd_q.put(None)
        for proc in self._procs:
            if not force:
                proc.join(timeout=10)
            if proc.is_alive():
                proc.terminate()
                proc.join(timeout=5)
            if proc.is_alive():
                proc.kill()
                proc.join(timeout=5)


@pytest.fixture(scope="module")
def _gloo_worker_pool():
    pool = _GlooWorkerPool()
    try:
        yield pool
    finally:
        pool.close()


def test_dsv41_target_backbone_layer_filter_excludes_dspark_draft_layers():
    cfg = SimpleNamespace(num_hidden_layers=40)
    assert decode.is_target_backbone_moe_layer("", cfg) is True
    assert (
        decode.is_target_backbone_moe_layer("language_model.model.layers.0.ffn", cfg)
        is True
    )
    assert (
        decode.is_target_backbone_moe_layer("language_model.model.layers.39.ffn", cfg)
        is True
    )
    assert decode.is_target_backbone_moe_layer("model.layers.40.ffn", cfg) is False
    assert decode.is_target_backbone_moe_layer("model.layers.42.ffn", cfg) is False


@pytest.mark.parametrize(
    ("dp_size", "ep_size", "expect_fast_path"),
    [
        (1, 2, False),  # TP2, DP1, EP2 -> forward() uses self.experts(...)
        (2, 4, True),  # TP2, DP2, EP4 -> forward() uses forward_dp_ep(...) + IXMM LL
    ],
)
def test_v41_moe_only_marks_layers_that_enter_forward_dp_ep(
    monkeypatch, dp_size, ep_size, expect_fast_path
):
    from contextlib import nullcontext

    from vllm_iluvatar.model_executor.layers.fused_moe.experts import (
        ilu_ixmm_w4a8 as w4a8_mod,
    )
    from vllm_iluvatar.model_executor.layers.quantization.backends.w4a8.nn_moe import (
        IluW4A8NNMoEMethod,
    )
    from vllm_iluvatar.models.deepseek_v41 import model as v41_mod

    tp_size = 2
    monkeypatch.setenv("VLLM_ILU_V41_IXMM_LL_DECODE", "1")
    monkeypatch.setenv("VLLM_ILU_DISABLE_DEEPEP", "1")
    monkeypatch.setattr(v41_mod.ilu_envs, "VLLM_ILU_DISABLE_DEEPEP", True)
    monkeypatch.setattr(v41_mod, "_DECODE_EP_BACKEND", None)
    monkeypatch.setattr(ep, "_DECODE_EP_BACKEND", None)
    monkeypatch.setattr(
        v41_mod, "get_tensor_model_parallel_world_size", lambda: tp_size
    )
    monkeypatch.setattr(v41_mod, "decode_graph_token_capacities", lambda *_a: (4,))
    monkeypatch.setattr(v41_mod.IluDeepseekV41MoE, "init_ep", lambda self: None)

    quant = object.__new__(IluW4A8NNMoEMethod)
    quant.moe_kernel = None

    routed_experts = SimpleNamespace(
        moe_config=SimpleNamespace(experts_per_token=2),
        w13_bias=None,
        w2_bias=None,
        w13_weight=None,
        w2_weight=None,
        global_num_experts=4,
        expert_map=None,
        apply_router_weight_on_input=False,
        _ensure_moe_quant_config_init=lambda: None,
    )
    shared = torch.nn.Module()
    shared.gate_up_proj = SimpleNamespace(scheme=None)
    shared.down_proj = SimpleNamespace(scheme=None)
    shared._layer = lambda x: x

    experts_calls = [0]

    class StubExpertsRunner(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self._quant_method = quant
            self.routed_experts = routed_experts
            self.shared_experts = SimpleNamespace(_layer=shared._layer)
            self.gate = lambda x: (
                torch.zeros((x.shape[0], 4), dtype=torch.float32),
                None,
            )
            self.router = SimpleNamespace(
                _hash_indices_table=None,
                bias_vl=None,
                select_experts=lambda hidden_states, **_kw: (
                    torch.full((hidden_states.shape[0], 2), 0.5, dtype=torch.float32),
                    torch.zeros((hidden_states.shape[0], 2), dtype=torch.int32),
                ),
            )
            self.routed_output_transform = None
            self.moe_config = SimpleNamespace(
                ep_size=ep_size,
                pcp_size=1,
                sp_size=1,
                hidden_dim=512,
                in_dtype=torch.bfloat16,
                experts_per_token=2,
                moe_parallel_config=SimpleNamespace(
                    dp_size=dp_size,
                    use_ep=True,
                    all2all_backend="deepep_low_latency",
                ),
            )

        def apply_routed_input_transform(self, x):
            return x, None

        def _maybe_add_zero_expert_output(self, x):
            return x

        def forward(self, hidden_states, **_kw):
            experts_calls[0] += 1
            return hidden_states + 1

    runner = StubExpertsRunner()
    monkeypatch.setattr(
        "vllm_iluvatar.models.deepseek_v41.common.moe.GateLinear",
        lambda **_kw: torch.nn.Linear(512, 4, bias=False),
    )
    monkeypatch.setattr(v41_mod, "FusedMoEFactory", lambda **_kw: runner)
    monkeypatch.setattr(v41_mod, "IluDeepseekV4Fp8MLP", lambda **_kw: shared)

    vllm_config = SimpleNamespace(
        model_config=SimpleNamespace(
            hf_config=SimpleNamespace(
                hidden_size=512,
                n_routed_experts=4,
                n_shared_experts=1,
                moe_intermediate_size=256,
                hidden_act="silu",
                swiglu_limit=7.0,
                num_experts_per_tok=2,
                norm_topk_prob=True,
                num_hidden_layers=40,
            )
        ),
        quant_config=None,
        parallel_config=SimpleNamespace(
            enable_expert_parallel=True,
            expert_placement_strategy="linear",
            use_ubatching=False,
            enable_eplb=False,
            eplb_config=SimpleNamespace(num_redundant_experts=0),
        ),
    )

    moe = v41_mod.IluDeepseekV41MoE(
        vllm_config, prefix="language_model.model.layers.0.ffn"
    )
    assert moe._uses_forward_dp_ep() is expect_fast_path
    assert getattr(routed_experts, decode._CAPACITIES_ATTR, None) == (
        (4,) if expect_fast_path else None
    )

    mock_ops = _mock_ixmm_ops()
    load_ops_spy = Mock(return_value=mock_ops)
    monkeypatch.setattr(decode, "_load_ixmm_ops", load_ops_spy)
    monkeypatch.setattr(w4a8_mod, "_load_ixmm_graph_group_gemm", lambda: Mock())
    monkeypatch.setattr(
        w4a8_mod.ops,
        "moe_group_gemm_swiglu_quant",
        lambda input,
        i8_output=None,
        output_scales=None,
        limit=None,
        *,
        group_layout=None,
        backend=None: (
            i8_output,
            output_scales,
        ),
        raising=False,
    )
    monkeypatch.setattr(decode.dist, "is_initialized", lambda: True)
    monkeypatch.setattr(decode.dist, "get_global_rank", lambda _g, r: r)
    monkeypatch.setattr(decode.dist, "barrier", lambda **_kw: None)
    monkeypatch.setattr(
        decode.dist, "broadcast_object_list", lambda payload, **_kw: None
    )
    monkeypatch.setattr(
        decode.dist,
        "all_gather_object",
        lambda out, vote, **_kw: out.__setitem__(slice(None), [vote] * len(out)),
    )

    ep_group = SimpleNamespace(
        rank_in_group=0,
        world_size=ep_size,
        ranks=list(range(ep_size)),
        cpu_group=object(),
    )
    tp_group = SimpleNamespace(rank_in_group=0, world_size=tp_size, ranks=[0, 1])
    compute = make_moe_compute(
        MoEComputeConfig(
            hidden=512,
            intermediate=256,
            local_num_experts=4 // ep_size,
            global_num_experts=4,
            activation="silu",
            limit=7.0,
        ),
        MoEComputeSelection("ixmm_w4a8", "NN", "ivcore11"),
    )
    weights = MoEWeights(
        compute.weight_spec,
        torch.zeros((4 // ep_size, 512, 256), dtype=torch.int8),
        torch.ones((4 // ep_size, 1, 512), dtype=torch.float32),
        torch.zeros((4 // ep_size, 256, 256), dtype=torch.int8),
        torch.ones((4 // ep_size, 1, 512), dtype=torch.float32),
    )

    state = decode.maybe_prepare_layer(
        routed_experts, compute, weights, ep_group=ep_group, tp_group=tp_group
    )
    if not expect_fast_path:
        assert state is None
        assert decode.get_layer_state(routed_experts) is None
        load_ops_spy.assert_not_called()
        mock_ops.dispatch_workspace_size.assert_not_called()
        mock_ops.combine_workspace_size.assert_not_called()
        mock_ops.tp_join_workspace_size.assert_not_called()
        mock_ops.shmem_init.assert_not_called()

        dp_ep_spy = Mock(side_effect=AssertionError("DP1 must not enter forward_dp_ep"))
        monkeypatch.setattr(moe, "forward_dp_ep", dp_ep_spy)
        hidden = torch.ones((4, 512), dtype=torch.bfloat16)
        out = moe.forward(hidden)
        torch.testing.assert_close(out, hidden + 1)
        assert experts_calls[0] == 1
        dp_ep_spy.assert_not_called()
        return

    assert state is not None
    assert decode.get_layer_state(routed_experts) is state
    assert mock_ops.dispatch_workspace_size.call_count > 0
    assert mock_ops.shmem_init.call_count == 1

    monkeypatch.setattr(
        moe,
        "_get_forward_dp_ep_ll_moe_kernel",
        Mock(side_effect=AssertionError("IXMM selection entered NVSM")),
    )
    monkeypatch.setattr(ep, "get_tp_group", lambda: tp_group)
    monkeypatch.setattr(ep, "get_tensor_model_parallel_world_size", lambda: tp_size)
    monkeypatch.setattr(ep, "get_tensor_model_parallel_rank", lambda: 0)
    fake_ctx = SimpleNamespace(
        cudagraph_runtime_mode=CUDAGraphMode.FULL,
        dp_metadata=SimpleNamespace(
            all_ranks_decode_only=True,
            sp_local_sizes=lambda _sp: nullcontext(),
            get_chunk_sizes_across_dp_rank=lambda: [4] * dp_size,
        ),
    )
    monkeypatch.setattr(ep, "get_forward_context", lambda: fake_ctx)
    monkeypatch.setattr(ep, "get_tp_group", lambda: tp_group)
    monkeypatch.setattr(decode, "get_ep_group", lambda: ep_group)
    monkeypatch.setattr(decode.torch.cuda, "is_current_stream_capturing", lambda: True)

    fast_path_calls = [0]

    def fake_decode_forward(layer_state, capacity, *_a, **_kw):
        assert layer_state is state
        assert capacity == 4
        fast_path_calls[0] += 1
        return torch.full((4, 512), 7.0, dtype=torch.bfloat16)

    monkeypatch.setattr(decode, "forward", fake_decode_forward)
    hidden = torch.ones((4, 512), dtype=torch.bfloat16)
    out = moe.forward(hidden)
    torch.testing.assert_close(out, torch.full((4, 512), 7.0, dtype=torch.bfloat16))
    assert fast_path_calls[0] == 1
    assert experts_calls[0] == 0


@pytest.mark.parametrize("fail_free", [False, True])
def test_symmetric_rollback_fences_then_releases_each_bucket_once(
    monkeypatch, fail_free
):
    ops = _mock_ixmm_ops()
    ops.shmem_alloc.side_effect = [0x100000, 0x200000, 0]
    cache = decode._IxmmLLGroupCache(ops=ops, shmem_initialized=True)
    device = torch.device("cuda:0")
    cache.devices.add(device)
    runtime = decode.IxmmLLRuntime(
        cache, decode.IxmmLLShapeSpec(2, 2, 512, 256, 2), (2, 4, 6)
    )
    group = SimpleNamespace(rank_in_group=0, world_size=2, cpu_group=object())
    monkeypatch.setattr(dist, "is_initialized", lambda: True)
    monkeypatch.setattr(
        dist,
        "all_gather_object",
        lambda out, vote, **kw: out.__setitem__(slice(None), [vote, vote]),
    )
    events = []
    monkeypatch.setattr(torch.cuda, "synchronize", lambda dev: events.append(dev))
    monkeypatch.setattr(dist, "barrier", lambda **kw: events.append("barrier"))

    def free(ptr):
        events.append(ptr)
        if fail_free and ptr == 0x100000:
            raise RuntimeError("free failed")

    ops.shmem_free.side_effect = free
    if fail_free:
        with pytest.raises(decode._InconsistentCollective, match="free failed"):
            runtime.initialize("cpu", group)
        assert cache.abort_session
        assert cache.allocated_ptrs == [0x100000]
    else:
        assert not runtime.initialize("cpu", group)
        assert not cache.allocated_ptrs
    assert not runtime.buffers
    cache.destroy(group)
    expected = [device, "barrier", 0x200000, 0x100000]
    assert events == (expected if fail_free else [*expected, "barrier"])


def test_cached_shape_still_usable_after_later_allocation_failure(monkeypatch):
    group = SimpleNamespace(rank_in_group=0, world_size=2, cpu_group=object())
    tp = SimpleNamespace(world_size=1)
    cache = decode._group_cache(group)
    cache.ops = _mock_ixmm_ops()
    cache.ops.shmem_alloc.side_effect = [0x100000, 0x200000, 0]
    cache.shmem_initialized = True
    monkeypatch.setenv("VLLM_ILU_V41_IXMM_LL_DECODE", "1")
    monkeypatch.setattr(dist, "is_initialized", lambda: True)
    monkeypatch.setattr(dist, "barrier", lambda **kw: None)
    monkeypatch.setattr(
        dist,
        "all_gather_object",
        lambda out, vote, **kw: out.__setitem__(slice(None), [vote, vote]),
    )
    a = decode.IxmmLLShapeSpec(2, 2, 512, 256, 2)
    b = decode.IxmmLLShapeSpec(2, 2, 512, 512, 2)
    runtime = decode.prepare_runtime("cpu", group, a, (2,), tp)
    assert runtime is not None
    assert decode.prepare_runtime("cpu", group, b, (2, 4), tp) is None
    assert cache.shmem_failed and not cache.abort_session
    assert decode.prepare_runtime("cpu", group, a, (2,), tp) is runtime
    assert decode.prepare_runtime("cpu", group, b, (2, 4), tp) is None
    assert cache.ops.shmem_alloc.call_count == 3
    assert cache.allocated_ptrs == [0x100000]
    cache.ops.shmem_free.assert_called_once_with(0x200000)


def test_inconsistent_model_layer_manifest_skips_all_shmem(monkeypatch):
    group = SimpleNamespace(rank_in_group=0, world_size=2, cpu_group=object())
    model = SimpleNamespace(named_modules=lambda: [])
    monkeypatch.setenv("VLLM_ILU_V41_IXMM_LL_DECODE", "1")

    def gather(reports, vote, **kwargs):
        assert vote == (True, ())
        reports[:] = [vote, (True, ("model.layers.0.ffn",))]

    monkeypatch.setattr(dist, "all_gather_object", gather)
    prepare = Mock()
    monkeypatch.setattr(decode, "maybe_prepare_layer", prepare)
    decode.prepare_model_decode(model, group, None)
    prepare.assert_not_called()


@pytest.mark.parametrize("capacities", [(2,), (), None])
def test_mr_ixmm_weights_can_bind_nvsm_batched_fallback(monkeypatch, capacities):
    from vllm_iluvatar.model_executor.layers.fused_moe.experts import (
        ilu_compute_experts,
    )
    from vllm_iluvatar.model_executor.layers.quantization.common import (
        moe_compute_binding as binding,
    )

    backend = make_moe_compute(
        MoEComputeConfig(
            hidden=256,
            intermediate=256,
            local_num_experts=2,
            global_num_experts=4,
            activation="silu",
            limit=7.0,
        ),
        MoEComputeSelection("ixmm_w4a8", "NN", "ivcore11"),
    )
    weights = MoEWeights(
        backend.weight_spec,
        torch.zeros(2, 256, 256, dtype=torch.int8),
        torch.full((2, 1, 512), 18.0),
        torch.zeros(2, 256, 128, dtype=torch.int8),
        torch.full((2, 1, 256), 36.0),
    )
    layer = torch.nn.Module()
    layer.w13_weight_scale = weights.w13_weight_scale
    layer.w2_weight_scale = weights.w2_weight_scale
    if capacities is not None:
        decode.enable_ixmm_ll_decode(layer, capacities)
    method = SimpleNamespace(
        _compute=backend, _runtime_weights=weights, moe=None, moe_quant_config=None
    )
    prepare = SimpleNamespace(
        activation_format=binding.FusedMoEActivationFormat.BatchedExperts
    )
    monkeypatch.setattr(binding, "shrink_ll_max_tokens_to_decode", lambda _: None)
    bind = Mock()
    monkeypatch.setattr(ilu_compute_experts, "bind_compute_experts", bind)
    binding.MoEComputeBindingMixin.select_gemm_impl(method, prepare, layer)
    fallback, converted = bind.call_args.args[:2]
    assert fallback.supports_batched_experts
    assert converted.spec.format_id == "ixinfer_w4a8_nn_v2"
    assert (
        converted.w13_weight is weights.w13_weight
        and converted.w2_weight is weights.w2_weight
    )
    assert torch.all(converted.w13_weight_scale == 1)
    assert torch.all(converted.w2_weight_scale == 2)

    binding.MoEComputeBindingMixin.select_gemm_impl(method, prepare, layer)
    rebound = bind.call_args.args[1]
    weights.w13_weight_scale.fill_(54)
    weights.w2_weight_scale.fill_(90)
    if capacities is None:
        from vllm.v1.worker.gpu_worker import Worker

        worker = _decode_worker(None, "deepseek_v41")
        worker.model_runner.get_draft_model = lambda: layer
        worker.model_runner.get_model = Mock(
            side_effect=AssertionError("target model accessed")
        )
        worker._weight_update_is_draft = True
        monkeypatch.setattr(Worker, "finish_weight_update", lambda self: None)
        worker.finish_weight_update()
    else:
        decode.refresh_model_decode_scales(layer)
    assert torch.all(converted.w13_weight_scale == 3)
    assert torch.all(converted.w2_weight_scale == 5)
    assert rebound.w13_weight_scale is converted.w13_weight_scale
    assert rebound.w2_weight_scale is converted.w2_weight_scale


def _decode_worker(model, model_type):
    from vllm_iluvatar.v1.worker.gpu_worker import IluWorker

    worker = object.__new__(IluWorker)
    worker.vllm_config = SimpleNamespace(
        model_config=SimpleNamespace(
            hf_config=SimpleNamespace(model_type=model_type), enforce_eager=True
        ),
        compilation_config=CompilationConfig(
            mode=CompilationMode.NONE, cudagraph_mode=CUDAGraphMode.NONE
        ),
        parallel_config=SimpleNamespace(
            enable_expert_parallel=True, data_parallel_size=8
        ),
        use_v2_model_runner=False,
    )
    worker.model_runner = SimpleNamespace(get_model=lambda: model)
    return worker


def _opt_in_decode_model(
    switch_env: str = decode.V41_IXMM_LL_DECODE_ENV,
    *,
    opt_in: bool = True,
):
    from vllm_iluvatar.model_executor.layers.fused_moe.ilu_fused_moe_ep import (
        IluFusedMoEEP,
    )

    owner = IluFusedMoEEP()
    routed = torch.nn.Module()
    if opt_in:
        decode.enable_ixmm_ll_decode(routed, (4,), switch_env=switch_env)
    owner.experts = SimpleNamespace(
        routed_experts=routed,
        shared_experts=object(),
        moe_config=SimpleNamespace(in_dtype=torch.bfloat16),
        _quant_method=SimpleNamespace(_compute=object(), _runtime_weights=object()),
    )
    return SimpleNamespace(named_modules=lambda: [("layer", owner)])


def _decode_owner_model(method, *, switch_env=None):
    from vllm_iluvatar.model_executor.layers.fused_moe.ilu_fused_moe_ep import (
        IluFusedMoEEP,
    )

    owner = IluFusedMoEEP()
    routed = torch.nn.Module()
    if switch_env is None:
        decode.enable_ixmm_ll_decode(routed, (4,))
    else:
        decode.enable_ixmm_ll_decode(routed, (4,), switch_env=switch_env)
    owner.experts = SimpleNamespace(
        routed_experts=routed,
        shared_experts=object(),
        moe_config=SimpleNamespace(in_dtype=torch.bfloat16),
        _quant_method=method,
    )
    return SimpleNamespace(named_modules=lambda: [("layer", owner)])


def _decode_binding_layer():
    return SimpleNamespace(
        moe_config=SimpleNamespace(
            hidden_dim=256,
            intermediate_size_per_partition=256,
            intermediate_size_per_partition_unpadded=None,
            ep_rank=0,
            ep_size=1,
            tp_size=1,
            tp_rank=0,
            moe_backend="auto",
        ),
        local_num_experts=2,
        global_num_experts=4,
        activation="silu",
        swiglu_limit=None,
        apply_router_weight_on_input=False,
        swiglu_alpha=None,
        swiglu_beta=None,
        ilu_quantize_before_expand=False,
    )


def _real_ixmm_w4a8_binding():
    selection = MoEComputeSelection("ixmm_w4a8", "NN", "ivcore11")
    compute = make_moe_compute(
        MoEComputeConfig(
            hidden=256,
            intermediate=256,
            local_num_experts=2,
            global_num_experts=4,
            activation="silu",
        ),
        selection,
    )
    weights = MoEWeights(
        compute.weight_spec,
        torch.zeros(2, 256, 256, dtype=torch.int8),
        torch.full((2, 1, 512), 18.0),
        torch.zeros(2, 256, 128, dtype=torch.int8),
        torch.full((2, 1, 256), 36.0),
    )
    return selection, weights


def _real_online_w4a8_method(monkeypatch):
    from vllm.model_executor.layers.fused_moe.fused_moe_method_base import (
        FusedMoEMethodBase,
    )

    from vllm_iluvatar.model_executor.layers.fused_moe.experts.ilu_compute_backend import (
        MoEComputeSelection,
    )
    from vllm_iluvatar.model_executor.layers.quantization.backends.native.moe import (
        IluNativeToW4A8MoEMethod,
    )

    monkeypatch.setattr(
        FusedMoEMethodBase,
        "__init__",
        lambda self, moe: setattr(self, "moe", moe),
    )
    layer = _decode_binding_layer()
    selection = MoEComputeSelection("ixmm_w4a8", "NN", "ivcore11")
    return IluNativeToW4A8MoEMethod(layer, selection), layer


def _real_mxfp8_method():
    from vllm_iluvatar.model_executor.layers.quantization.backends.mxfp8.moe import (
        IluMxFp8MoEMethod,
    )

    return (
        IluMxFp8MoEMethod(quant_config=None, moe_config=MagicMock()),
        _decode_binding_layer(),
    )


def _self_vote_gather(output, vote, **_kwargs):
    output[:] = [vote] * len(output)


def _run_worker_load_model(monkeypatch, model, model_type="llama"):
    import vllm.distributed
    import vllm.envs
    from vllm.v1.worker.gpu_worker import Worker

    from vllm_iluvatar.v1.worker.gpu import merged_dp_sync

    worker = _decode_worker(model, model_type)
    monkeypatch.setattr(Worker, "load_model", lambda self: None)
    monkeypatch.setattr(
        merged_dp_sync, "validate_dp_sync_config", lambda *_args, **_kwargs: None
    )
    monkeypatch.setattr(vllm.envs, "VLLM_ILU_DP_VOCAB_GROUP_SIZE", 0, raising=False)
    ep_group, tp_group = object(), object()
    monkeypatch.setattr(vllm.distributed, "get_ep_group", lambda: ep_group)
    monkeypatch.setattr(vllm.distributed, "get_tp_group", lambda: tp_group)
    prepare = Mock()
    monkeypatch.setattr(decode, "prepare_model_decode", prepare)
    worker.load_model()
    return prepare, ep_group, tp_group


def test_worker_enters_prepare_model_decode_for_all_ep_dp_models(monkeypatch):
    plain = torch.nn.Module()
    prepare, ep_group, tp_group = _run_worker_load_model(
        monkeypatch, plain, "deepseek_v41"
    )
    prepare.assert_called_once_with(plain, ep_group, tp_group)

    model = _opt_in_decode_model()
    prepare, ep_group, tp_group = _run_worker_load_model(monkeypatch, model, "llama")
    prepare.assert_called_once_with(model, ep_group, tp_group)


def test_worker_enters_prepare_model_decode_with_m3_switch_off(monkeypatch):
    monkeypatch.setenv("VLLM_ILU_MINIMAX_M3_IXMM_LL_DECODE", "0")
    model = _opt_in_decode_model(
        decode.MINIMAX_M3_IXMM_LL_DECODE_ENV, opt_in=False
    )
    prepare, ep_group, tp_group = _run_worker_load_model(
        monkeypatch, model, "minimax_m3"
    )
    prepare.assert_called_once_with(model, ep_group, tp_group)


def test_worker_enters_collective_with_inconsistent_layer_manifest(monkeypatch):
    import vllm.distributed
    import vllm.envs
    from vllm.v1.worker.gpu_worker import Worker

    from vllm_iluvatar.v1.worker.gpu import merged_dp_sync

    model = torch.nn.Module()
    worker = _decode_worker(model, "minimax_m3")
    monkeypatch.setattr(Worker, "load_model", lambda self: None)
    monkeypatch.setattr(
        merged_dp_sync, "validate_dp_sync_config", lambda *_args, **_kwargs: None
    )
    monkeypatch.setattr(vllm.envs, "VLLM_ILU_DP_VOCAB_GROUP_SIZE", 0, raising=False)
    monkeypatch.setenv("VLLM_ILU_V41_IXMM_LL_DECODE", "1")
    ep_group = SimpleNamespace(rank_in_group=0, world_size=2, cpu_group=object())
    tp_group = SimpleNamespace(world_size=1)
    monkeypatch.setattr(vllm.distributed, "get_ep_group", lambda: ep_group)
    monkeypatch.setattr(vllm.distributed, "get_tp_group", lambda: tp_group)
    votes = []

    def gather(output, vote, **kwargs):
        votes.append(vote)
        output[:] = [vote, (True, ("model.layers.0.ffn",))]

    monkeypatch.setattr(decode.dist, "all_gather_object", gather)
    prepare_layer = Mock()
    monkeypatch.setattr(decode, "maybe_prepare_layer", prepare_layer)

    worker.load_model()

    assert votes == [(True, ())]
    prepare_layer.assert_not_called()


def test_worker_empty_manifest_normal_load_still_enters_vote(monkeypatch):
    import vllm.distributed
    import vllm.envs
    from vllm.v1.worker.gpu_worker import Worker

    from vllm_iluvatar.v1.worker.gpu import merged_dp_sync

    model = torch.nn.Module()
    worker = _decode_worker(model, "minimax_m3")
    monkeypatch.setattr(Worker, "load_model", lambda self: None)
    monkeypatch.setattr(
        merged_dp_sync, "validate_dp_sync_config", lambda *_args, **_kwargs: None
    )
    monkeypatch.setattr(vllm.envs, "VLLM_ILU_DP_VOCAB_GROUP_SIZE", 0, raising=False)
    monkeypatch.setenv("VLLM_ILU_V41_IXMM_LL_DECODE", "1")
    ep_group = SimpleNamespace(rank_in_group=0, world_size=2, cpu_group=object())
    tp_group = SimpleNamespace(world_size=1)
    monkeypatch.setattr(vllm.distributed, "get_ep_group", lambda: ep_group)
    monkeypatch.setattr(vllm.distributed, "get_tp_group", lambda: tp_group)
    votes = []

    def gather(output, vote, **kwargs):
        votes.append(vote)
        output[:] = [vote] * len(output)

    monkeypatch.setattr(decode.dist, "all_gather_object", gather)
    prepare_layer = Mock()
    monkeypatch.setattr(decode, "maybe_prepare_layer", prepare_layer)

    worker.load_model()

    assert votes == [(True, ())]
    prepare_layer.assert_not_called()


def test_offline_compressed_tensors_w4a8_logs_method_and_missing_bindings(
    monkeypatch, caplog
):
    from compressed_tensors.quantization import QuantizationStrategy

    from vllm_iluvatar.model_executor.layers.quantization.compressed_tensors.compressed_tensors_moe import (  # noqa: E501
        ilu_compressed_tensors_moe_w4a8_int8 as w4a8_moe,
    )

    method = w4a8_moe.IluCompressedTensorsW4A8Int8MoEMethod(
        weight_quant=SimpleNamespace(
            group_size=None,
            strategy=QuantizationStrategy.CHANNEL,
            symmetric=True,
        ),
        input_quant=SimpleNamespace(
            strategy=QuantizationStrategy.TOKEN,
            dynamic=True,
        ),
        moe=SimpleNamespace(has_bias=False, num_experts=8, ep_size=2),
        ilu_params={"gemm_format": "NN", "pack_version": 1},
    )
    assert getattr(method, "_compute", None) is None
    assert getattr(method, "_runtime_weights", None) is None
    model = _decode_owner_model(
        method, switch_env=decode.MINIMAX_M3_IXMM_LL_DECODE_ENV
    )
    monkeypatch.setenv("VLLM_ILU_MINIMAX_M3_IXMM_LL_DECODE", "1")
    monkeypatch.setenv("VLLM_ILU_V41_IXMM_LL_DECODE", "0")
    ep_group = SimpleNamespace(rank_in_group=0, world_size=2, cpu_group=object())
    tp_group = SimpleNamespace(world_size=1)
    votes = []

    def gather(output, vote, **kwargs):
        votes.append(vote)
        output[:] = [vote] * len(output)

    monkeypatch.setattr(decode.dist, "all_gather_object", gather)
    prepare = Mock()
    monkeypatch.setattr(decode, "maybe_prepare_layer", prepare)
    with caplog.at_level("WARNING", logger=decode.logger.name):
        decode.prepare_model_decode(model, ep_group, tp_group)

    assert votes == [(False, ())]
    prepare.assert_not_called()
    assert "IluCompressedTensorsW4A8Int8MoEMethod" in caplog.text
    assert "_compute" in caplog.text
    assert "_runtime_weights" in caplog.text


@pytest.mark.parametrize("kind", ["online_w4a8", "mxfp8"])
def test_real_online_and_mxfp8_methods_enter_decode_layer_plan(monkeypatch, kind):
    if kind == "online_w4a8":
        method, layer = _real_online_w4a8_method(monkeypatch)
    else:
        method, layer = _real_mxfp8_method()
    selection, weights = _real_ixmm_w4a8_binding()
    method.selection = selection
    method._bind_compute(layer, weights)

    assert method._runtime_weights is weights
    model = _decode_owner_model(method)
    monkeypatch.setenv("VLLM_ILU_V41_IXMM_LL_DECODE", "1")
    ep_group = SimpleNamespace(rank_in_group=0, world_size=2, cpu_group=object())
    tp_group = SimpleNamespace(world_size=1)
    monkeypatch.setattr(decode.dist, "all_gather_object", _self_vote_gather)
    prepared = []
    monkeypatch.setattr(
        decode,
        "maybe_prepare_layer",
        lambda routed, compute, weights, **kw: prepared.append(
            (routed, compute, weights)
        ),
    )

    decode.prepare_model_decode(model, ep_group, tp_group)

    assert len(prepared) == 1
    assert prepared[0][1] is method._compute
    assert prepared[0][2] is weights


def test_real_mxfp8_method_logs_only_missing_runtime_weights(monkeypatch, caplog):
    method, _layer = _real_mxfp8_method()
    selection, _weights = _real_ixmm_w4a8_binding()
    method._compute = make_moe_compute(
        MoEComputeConfig(
            hidden=256,
            intermediate=256,
            local_num_experts=2,
            global_num_experts=4,
            activation="silu",
        ),
        selection,
    )
    method._runtime_weights = None
    model = _decode_owner_model(
        method, switch_env=decode.MINIMAX_M3_IXMM_LL_DECODE_ENV
    )
    monkeypatch.setenv("VLLM_ILU_MINIMAX_M3_IXMM_LL_DECODE", "1")
    monkeypatch.setenv("VLLM_ILU_V41_IXMM_LL_DECODE", "0")
    ep_group = SimpleNamespace(rank_in_group=0, world_size=2, cpu_group=object())
    tp_group = SimpleNamespace(world_size=1)
    monkeypatch.setattr(decode.dist, "all_gather_object", _self_vote_gather)
    monkeypatch.setattr(decode, "maybe_prepare_layer", Mock())
    with caplog.at_level("WARNING", logger=decode.logger.name):
        decode.prepare_model_decode(model, ep_group, tp_group)

    assert "IluMxFp8MoEMethod" in caplog.text
    assert "missing _runtime_weights" in caplog.text
    assert "missing _compute" not in caplog.text


def test_prepare_model_decode_uses_layer_recorded_switch(monkeypatch):
    calls = []
    monkeypatch.setattr(
        decode, "maybe_prepare_layer", lambda *args, **kwargs: calls.append(args[0])
    )

    def gather(output, vote, group=None):
        output[:] = [vote] * len(output)

    monkeypatch.setattr(decode.dist, "all_gather_object", gather)
    ep_group = SimpleNamespace(world_size=2, rank_in_group=0, cpu_group=object())
    tp_group = SimpleNamespace(world_size=1)

    def make_model(routed):
        from vllm_iluvatar.model_executor.layers.fused_moe.ilu_fused_moe_ep import (
            IluFusedMoEEP,
        )

        owner = IluFusedMoEEP()
        owner.experts = SimpleNamespace(
            routed_experts=routed,
            shared_experts=object(),
            moe_config=SimpleNamespace(in_dtype=torch.bfloat16),
            _quant_method=SimpleNamespace(
                _compute=object(), _runtime_weights=object()
            ),
        )
        return SimpleNamespace(named_modules=lambda: [("layer", owner)])

    monkeypatch.setenv("VLLM_ILU_V41_IXMM_LL_DECODE", "1")
    monkeypatch.setenv("VLLM_ILU_MINIMAX_M3_IXMM_LL_DECODE", "0")
    m3_layer = SimpleNamespace()
    decode.enable_ixmm_ll_decode(
        m3_layer, (4,), switch_env=decode.MINIMAX_M3_IXMM_LL_DECODE_ENV
    )
    decode.prepare_model_decode(make_model(m3_layer), ep_group, tp_group)
    assert calls == []

    v41_layer = SimpleNamespace()
    decode.enable_ixmm_ll_decode(v41_layer, (4,))
    decode.prepare_model_decode(make_model(v41_layer), ep_group, tp_group)
    assert calls == [v41_layer]


def test_kernel_format_reload_refreshes_both_ixmm_scales_in_place(monkeypatch):
    from vllm.v1.worker.gpu_model_runner import GPUModelRunner
    from vllm.v1.worker.gpu_worker import Worker

    compute = make_moe_compute(
        MoEComputeConfig(
            hidden=256, intermediate=256, local_num_experts=2, global_num_experts=4
        ),
        MoEComputeSelection("ixinfer_w4a8", "NN", "ivcore11"),
    )
    layer = torch.nn.Module()
    layer.w13_weight = torch.zeros(2, 256, 256, dtype=torch.int8)
    layer.w2_weight = torch.zeros(2, 256, 128, dtype=torch.int8)
    layer.w13_weight_scale = torch.nn.Parameter(
        torch.ones(2, 1, 512), requires_grad=False
    )
    layer.w2_weight_scale = torch.nn.Parameter(
        torch.ones(2, 1, 256), requires_grad=False
    )
    monkeypatch.setattr(
        "vllm_iluvatar.model_executor.layers.fused_moe.experts.ilu_ixmm_w4a8._load_ixmm_graph_group_gemm",
        lambda: Mock(),
    )

    def grouped_swiglu(*, group_layout, backend):
        pass

    monkeypatch.setattr(
        "vllm_iluvatar.model_executor.layers.fused_moe.experts.ilu_ixmm_w4a8.ops.moe_group_gemm_swiglu_quant",
        grouped_swiglu,
    )
    with torch.inference_mode():
        bound = compute.prepare_ixmm_nn_weights(
            MoEWeights.from_layer(layer, compute.weight_spec)
        )
    layer._ilu_ixmm_ll_state = decode.IxmmLLLayerState(
        SimpleNamespace(closed=False), compute, bound
    )
    scales = (bound.w13_weight_scale, bound.w2_weight_scale)
    addresses = [t.data_ptr() for t in scales]
    worker = _decode_worker(layer, "deepseek_v41")
    runner = worker.model_runner
    runner.lora_config = None
    runner.model_config = SimpleNamespace(quantization="w4a8")
    runner.reset_lora_state = runner.reset_encoder_cache = runner.reset_mm_cache = (
        Mock()
    )
    monkeypatch.setattr(
        Worker,
        "reload_weights",
        lambda self, **kw: GPUModelRunner.reload_weights(self.model_runner, **kw),
    )
    for name, value in (("w13_weight_scale", 2), ("w2_weight_scale", 5)):
        worker.reload_weights(
            weights_iterator=[(name, torch.full_like(getattr(layer, name), value))],
            is_checkpoint_format=False,
        )
    assert torch.all(scales[0] == 36)
    assert torch.all(scales[1] == 90)
    assert [
        bound.w13_weight_scale.data_ptr(),
        bound.w2_weight_scale.data_ptr(),
    ] == addresses

    def finish_transfer(self):
        layer.w2_weight_scale.fill_(7)

    monkeypatch.setattr(Worker, "finish_weight_update", finish_transfer)
    worker._weight_update_is_draft = False
    worker.finish_weight_update()
    assert torch.all(scales[0] == 36)
    assert torch.all(scales[1] == 126)
    assert [
        bound.w13_weight_scale.data_ptr(),
        bound.w2_weight_scale.data_ptr(),
    ] == addresses


def test_v4_w13_layout_bijection_and_dispatch(monkeypatch):
    from vllm_iluvatar.model_executor.layers.fused_moe.experts import (
        ilu_ixmm_w4a8 as w4a8,
    )

    def ref_preswizzle(w_log: torch.Tensor) -> torch.Tensor:
        e, k, n = w_log.shape
        x = w_log.reshape(e, k // 32, 32, n // 32, 32).clone()
        tr, bl = x[:, :, :16, :, 16:].clone(), x[:, :, 16:, :, :16].clone()
        x[:, :, :16, :, 16:], x[:, :, 16:, :, :16] = bl, tr
        j = torch.arange(32)
        perm = j // 2 + (j & 1) * 16
        col = torch.arange(n)
        idx = (col // 32) * 32 + perm[col % 32]
        sw = x.reshape(e, k, n).index_select(-1, idx)
        lo = sw[..., 0::2].to(torch.uint8) & 0x0F
        hi = sw[..., 1::2].to(torch.uint8) & 0x0F
        return (lo | (hi << 4)).view(torch.int8).contiguous()

    def ref_pack_v4(w_log: torch.Tensor) -> torch.Tensor:
        e, k, n = w_log.shape
        x = w_log.reshape(e, k // 32, 2, 4, 4, n // 64, 4, 16)
        lo = x[:, :, 0].to(torch.uint8) & 0x0F
        hi = x[:, :, 1].to(torch.uint8) & 0x0F
        return (
            (lo | (hi << 4))
            .permute(0, 1, 4, 5, 2, 6, 3)
            .contiguous()
            .view(torch.int8)
            .reshape(e, k, n // 2)
        )

    torch.manual_seed(7)
    w_log = torch.randint(-8, 8, (2, 256, 256), dtype=torch.int8)
    w_nn = ref_preswizzle(w_log)
    assert torch.equal(w4a8._nn_to_logical(w_nn), w_log)
    w_v4 = ref_pack_v4(w_log)
    assert torch.equal(w4a8._v4_to_logical(w_v4), w_log)
    assert torch.equal(w4a8.v4_to_nn(w_v4), w_nn)

    v4_gemm_mock = Mock()
    ixmm_swiglu_mock = Mock()
    monkeypatch.setattr(w4a8, "_load_ixmm_v4_ops", lambda: (v4_gemm_mock, ref_pack_v4))
    monkeypatch.setattr(w4a8, "_load_ixmm_swiglu_quant", lambda: ixmm_swiglu_mock)
    monkeypatch.setattr(w4a8, "_V4_WEIGHT_REGISTRY", {})

    compute = make_moe_compute(
        MoEComputeConfig(
            hidden=256,
            intermediate=256,
            local_num_experts=2,
            global_num_experts=4,
            activation="silu",
            limit=10.0,
        ),
        MoEComputeSelection("ixmm_w4a8", "NN", "ivcore11"),
    )
    scale = torch.ones((2, 512), dtype=torch.float32)
    w13 = w_v4.clone()
    w4a8._V4_WEIGHT_REGISTRY[w13.data_ptr()] = (
        w4a8.weakref.ref(w13),
        scale,
        w13._version,
        w4a8._v4_weight_fingerprint(w13),
    )
    assert w4a8.is_v4_weight(w13)

    weights = MoEWeights(
        compute.weight_spec,
        w13,
        scale,
        torch.zeros((2, 256, 128), dtype=torch.int8),
        torch.ones((2, 256), dtype=torch.float32),
    )
    x = torch.zeros((4, 256), dtype=torch.int8)
    sx = torch.ones(4, dtype=torch.float32)
    layout = torch.tensor([[0, 2, 0], [2, 4, 1]], dtype=torch.int32)
    fc1_out = torch.zeros((4, 512), dtype=torch.bfloat16)
    act_out = torch.zeros((4, 256), dtype=torch.int8)
    act_scale = torch.zeros(4, dtype=torch.float32)
    compute.run_ixmm_fc1_act_quant(
        x,
        sx,
        weights,
        layout,
        fc1_out=fc1_out,
        act_out=act_out,
        act_scale_out=act_scale,
    )
    v4_gemm_mock.assert_called_once_with(x, w13, sx, scale, layout, fc1_out)
    ixmm_swiglu_mock.assert_called_once_with(
        fc1_out, layout, act_out, act_scale, 0, 10.0
    )


def test_tp1_fused_dispatch_shared_and_combine_shared_x(monkeypatch):
    capacity, hidden, inter = 4, 512, 256
    buf = decode.IxmmLLShapeBuffers(
        dispatch=torch.zeros(8, dtype=torch.int8),
        combine=torch.zeros(8, dtype=torch.int8),
        scale=torch.zeros(capacity, dtype=torch.float32),
        recv=torch.zeros((16, hidden), dtype=torch.int8),
        recv_scale=torch.ones(16, dtype=torch.float32),
        natural=torch.tensor([[0, 2, 0], [2, 4, 1]], dtype=torch.int32),
        hot=torch.tensor([[2, 4, 1], [0, 2, 0]], dtype=torch.int32),
        routes=torch.full((16,), -1, dtype=torch.int32),
        fc1=torch.zeros((16, 2 * inter), dtype=torch.bfloat16),
        act=torch.zeros((16, inter), dtype=torch.int8),
        act_scale=torch.zeros(16, dtype=torch.float32),
        out=torch.zeros((capacity, hidden), dtype=torch.bfloat16),
        quant_a=torch.zeros((capacity, hidden), dtype=torch.int8),
        shared_fc1=torch.zeros((capacity, 2 * inter), dtype=torch.bfloat16),
        shared_act=torch.zeros((capacity, inter), dtype=torch.int8),
        shared_scale=torch.zeros(capacity, dtype=torch.float32),
        shared_out=torch.full((capacity, hidden), 3.0, dtype=torch.bfloat16),
        shared_layout=torch.tensor([[0, capacity]], dtype=torch.int32),
    )
    events = []
    send_fc1 = Mock(side_effect=lambda *a, **kw: events.append("send_fc1"))
    swiglu = Mock(side_effect=lambda *a, **kw: events.append("swiglu"))
    recv_fc2 = Mock(side_effect=lambda *a, **kw: events.append("recv_fc2"))
    combine_calls = []

    def fake_combine(*args, **kwargs):
        events.append("combine")
        combine_calls.append((args, kwargs))

    runtime = SimpleNamespace(
        spec=decode.IxmmLLShapeSpec(2, 2, hidden, inter, 2),
        buffers={capacity: buf},
        has_fused_tp1_shared=True,
        ops=SimpleNamespace(
            fused_dispatch_send_fc1=send_fc1,
            fused_dispatch_recv_fc2=recv_fc2,
            swiglu_quant=swiglu,
            combine=fake_combine,
            combine_supports_shared_x=True,
        ),
    )
    compute = SimpleNamespace(
        run_ixmm_fc1_act_quant=Mock(
            side_effect=lambda *a, **kw: (
                events.append("fc1"),
                (buf.act, buf.act_scale),
            )[1]
        )
    )
    weights = MoEWeights(
        MoEWeightSpec("ixmm_w4a8_nn", "NN", torch.int8),
        torch.zeros(1, dtype=torch.int8),
        torch.ones(1),
        torch.zeros(1, dtype=torch.int8),
        torch.ones(1),
    )
    state = decode.IxmmLLLayerState(runtime=runtime, compute=compute, weights=weights)  # type: ignore[arg-type]

    w_s13 = torch.zeros((hidden, 2 * inter), dtype=torch.int8)
    s_s13 = torch.ones(2 * inter, dtype=torch.float32)
    w_s2 = torch.zeros((inter, hidden), dtype=torch.int8)
    s_s2 = torch.ones(hidden, dtype=torch.float32)
    monkeypatch.setattr(
        decode,
        "_extract_w8a8_shared_params",
        lambda *_a: (w_s13, s_s13, w_s2, s_s2, 10.0),
    )
    monkeypatch.setattr(
        decode.ixf_ops,
        "dynamic_scaled_int8_quant",
        lambda q, x, s: (events.append("quant"), (q, s))[1],
    )
    shared_layer = Mock(side_effect=AssertionError("eager shared_layer must not run"))
    hidden_in = torch.ones((capacity, hidden), dtype=torch.bfloat16)
    ids = torch.zeros((capacity, 2), dtype=torch.int32)
    topk_w = torch.ones((capacity, 2), dtype=torch.float32)
    tp_group = SimpleNamespace(world_size=1, rank_in_group=0)

    out = decode.forward(
        state,
        capacity,
        hidden_in,
        ids,
        topk_w,
        shared_layer,
        hidden_in,
        1.5,
        None,
        tp_group,
    )
    assert out is buf.out
    assert events == ["quant", "send_fc1", "swiglu", "recv_fc2", "fc1", "combine"]
    assert len(combine_calls) == 1
    assert combine_calls[0][1] == {
        "shared_x": buf.shared_out,
        "router_scale": 1.5,
        "shared_scale": 1.0,
    }


def test_tp_join_uses_preallocated_out_and_tp_team(monkeypatch):
    full = torch.arange(1, 5, dtype=torch.bfloat16)[:, None].expand(4, 512).contiguous()
    hidden = full[:2]
    tp_out = torch.empty((4, 512), dtype=torch.bfloat16)
    captured = {}

    def tp_join(
        local, shared, counts, out, workspace, *, router_scale, shared_scale, team
    ):
        captured["out"] = out
        captured["team"] = team
        out.copy_(shared)

    runtime = SimpleNamespace(
        dispatch_send=lambda x, ids: x,
        dispatch_recv=Mock(),
        ops=SimpleNamespace(tp_join=Mock(side_effect=tp_join)),
        tp_workspace=object(),
        tp_out=tp_out,
        tp_team=7,
    )
    weights = MoEWeights(
        MoEWeightSpec("ixmm_w4a8_nn", "NN", torch.int8),
        torch.ones(1, dtype=torch.int8),
        torch.ones(1),
        torch.ones(1, dtype=torch.int8),
        torch.ones(1),
    )
    state = decode.IxmmLLLayerState(
        runtime=runtime,  # type: ignore[arg-type]
        compute=SimpleNamespace(),  # type: ignore[arg-type]
        weights=weights,
    )
    monkeypatch.setattr(decode, "run_routed_experts", lambda x, *_: x.clone())
    tp_group = SimpleNamespace(world_size=2, rank_in_group=0)
    out = decode.forward(
        state,
        2,
        hidden,
        torch.zeros((2, 2), dtype=torch.int32),
        torch.ones((2, 2), dtype=torch.float32),
        lambda x: x,
        full,
        1.0,
        [2, 2],
        tp_group,
        use_fused_ag_ar=True,
    )
    assert out.data_ptr() == tp_out.data_ptr()
    assert captured["out"].data_ptr() == tp_out.data_ptr()
    assert captured["team"] == 7


def test_prepare_model_decode_discovers_perf_ivcore11_moe(monkeypatch):
    from vllm_iluvatar.model_executor.layers.fused_moe.ilu_fused_moe_ep import (
        IluFusedMoEEP,
    )

    class _PerfMoE(torch.nn.Module, IluFusedMoEEP):
        def __init__(self, *, with_shared: bool = True):
            super().__init__()
            routed = torch.nn.Module()
            decode.enable_ixmm_ll_decode(routed, (4,))
            method = SimpleNamespace(_compute=object(), _runtime_weights=object())
            self.experts = SimpleNamespace(
                routed_experts=routed,
                shared_experts=object() if with_shared else None,
                moe_config=SimpleNamespace(in_dtype=torch.bfloat16),
                _quant_method=method,
            )

    model = torch.nn.Module()
    model.add_module("layer0_ffn", _PerfMoE(with_shared=True))
    model.add_module("layer1_no_shared", _PerfMoE(with_shared=False))
    ep_group = SimpleNamespace(rank_in_group=0, world_size=2, cpu_group=object())
    tp_group = SimpleNamespace(rank_in_group=0, world_size=1)
    monkeypatch.setenv("VLLM_ILU_V41_IXMM_LL_DECODE", "1")
    monkeypatch.setattr(
        dist,
        "all_gather_object",
        lambda out, vote, **_kw: out.__setitem__(slice(None), [vote] * len(out)),
    )
    prepared = []
    monkeypatch.setattr(
        decode,
        "maybe_prepare_layer",
        lambda routed, compute, weights, **kw: prepared.append((routed, kw)),
    )
    decode.prepare_model_decode(model, ep_group, tp_group)
    assert len(prepared) == 1
    assert prepared[0][1] == {"ep_group": ep_group, "tp_group": tp_group}


def test_ensure_shmem_defaults_intra_node_nvshmem_env(monkeypatch):
    monkeypatch.delenv("NVSHMEM_REMOTE_TRANSPORT", raising=False)
    monkeypatch.delenv("NVSHMEM_BOOTSTRAP_UID_SOCK_IFNAME", raising=False)
    seen: dict[str, str | None] = {}

    def _get_uid():
        seen["uid_transport"] = os.environ.get("NVSHMEM_REMOTE_TRANSPORT")
        seen["uid_ifname"] = os.environ.get("NVSHMEM_BOOTSTRAP_UID_SOCK_IFNAME")
        return b"x" * 64

    def _init(rank, world, uid):
        seen["init_transport"] = os.environ.get("NVSHMEM_REMOTE_TRANSPORT")
        seen["init_ifname"] = os.environ.get("NVSHMEM_BOOTSTRAP_UID_SOCK_IFNAME")

    ops = SimpleNamespace(shmem_get_uid=_get_uid, shmem_init=_init, uid_size=64)
    cache = decode._IxmmLLGroupCache(ops=ops)
    group = SimpleNamespace(rank_in_group=0, world_size=16, cpu_group=object())
    monkeypatch.setattr(decode.dist, "get_global_rank", lambda _g, r: r)
    monkeypatch.setattr(
        decode.dist, "broadcast_object_list", lambda payload, **_kw: None
    )
    monkeypatch.setattr(decode.dist, "is_initialized", lambda: False)
    assert cache.ensure_shmem(group) is True
    assert seen == {
        "uid_transport": "none",
        "uid_ifname": "lo",
        "init_transport": "none",
        "init_ifname": "lo",
    }

    # Explicit caller overrides must be preserved.
    monkeypatch.setenv("NVSHMEM_REMOTE_TRANSPORT", "ibrc")
    monkeypatch.setenv("NVSHMEM_BOOTSTRAP_UID_SOCK_IFNAME", "eth0")
    cache2 = decode._IxmmLLGroupCache(ops=ops)
    assert cache2.ensure_shmem(group) is True
    assert seen["uid_transport"] == "ibrc"
    assert seen["uid_ifname"] == "eth0"

    # Multi-node EP (detected via cpu_group hostnames) must return False
    # cleanly without touching NVSHMEM env vars or attempting loopback UID.
    monkeypatch.delenv("NVSHMEM_REMOTE_TRANSPORT", raising=False)
    monkeypatch.delenv("NVSHMEM_BOOTSTRAP_UID_SOCK_IFNAME", raising=False)
    monkeypatch.setattr(decode.dist, "is_initialized", lambda: True)
    monkeypatch.setattr(
        decode.dist,
        "all_gather_object",
        lambda out, val, **_kw: out.__setitem__(
            slice(None), ["node-a"] * 8 + ["node-b"] * 8
        ),
    )
    multi_ops = SimpleNamespace(
        shmem_get_uid=Mock(side_effect=AssertionError("must not call shmem_get_uid")),
        shmem_init=Mock(side_effect=AssertionError("must not call shmem_init")),
        uid_size=64,
    )
    cache3 = decode._IxmmLLGroupCache(ops=multi_ops)
    assert cache3.ensure_shmem(group) is False
    assert cache3.shmem_failed is True
    assert "NVSHMEM_REMOTE_TRANSPORT" not in os.environ
    assert "NVSHMEM_BOOTSTRAP_UID_SOCK_IFNAME" not in os.environ
    monkeypatch.setattr(decode.dist, "is_initialized", lambda: False)

    # Failed shmem_init / UID must restore added env vars so fallback stays clean.
    bad_ops = SimpleNamespace(
        shmem_get_uid=Mock(side_effect=RuntimeError("no uid")),
        shmem_init=Mock(),
        uid_size=64,
    )
    cache4 = decode._IxmmLLGroupCache(ops=bad_ops)
    assert cache4.ensure_shmem(group) is False
    assert "NVSHMEM_REMOTE_TRANSPORT" not in os.environ
    assert "NVSHMEM_BOOTSTRAP_UID_SOCK_IFNAME" not in os.environ

    init_fail_ops = SimpleNamespace(
        shmem_get_uid=lambda: b"x" * 64,
        shmem_init=Mock(side_effect=RuntimeError("init boom")),
        uid_size=64,
    )
    cache5 = decode._IxmmLLGroupCache(ops=init_fail_ops)
    with pytest.raises(decode._WorkspaceUnavailable):
        cache5.ensure_shmem(group)
    assert "NVSHMEM_REMOTE_TRANSPORT" not in os.environ
    assert "NVSHMEM_BOOTSTRAP_UID_SOCK_IFNAME" not in os.environ


def test_extract_w8a8_shared_params_handles_real_activations():
    from vllm.config import VllmConfig, set_current_vllm_config

    from vllm_iluvatar.model_executor.layers.activation import (
        IluSiluAndMul,
        IluSiluAndMulWithClamp,
        IluSwigluStepAndMul,
    )

    with set_current_vllm_config(VllmConfig()):
        assert (
            decode._extract_shared_swiglu_limit(
                IluSiluAndMulWithClamp(swiglu_limit=7.0)
            )
            == 7.0
        )
        assert (
            decode._extract_shared_swiglu_limit(
                IluSiluAndMulWithClamp(swiglu_limit=7.0, alpha=2.0)
            )
            is None
        )
        assert (
            decode._extract_shared_swiglu_limit(
                IluSiluAndMulWithClamp(swiglu_limit=7.0, beta=0.5)
            )
            is None
        )
        assert decode._extract_shared_swiglu_limit(IluSiluAndMul()) == -1.0
        assert (
            decode._extract_shared_swiglu_limit(IluSwigluStepAndMul(limit=7.0)) is None
        )


def test_try_fused_router_gate_topk_respects_disable_env(monkeypatch):
    monkeypatch.setenv("VLLM_ILU_FUSED_ROUTER_GATE_TOPK", "0")
    router_fn = Mock()
    runtime = SimpleNamespace(
        ops=SimpleNamespace(router_gate_topk=router_fn),
        router_workspace=torch.empty(16, dtype=torch.uint8),
        router_weights=torch.empty((2, 2), dtype=torch.float32),
        router_ids=torch.empty((2, 2), dtype=torch.int32),
        router_max_tokens=2,
        spec=SimpleNamespace(local_experts=2, ep_size=2, hidden_size=64, top_k=2),
    )
    state = decode.IxmmLLLayerState(runtime, SimpleNamespace(), SimpleNamespace())
    hidden = torch.zeros((2, 64), dtype=torch.bfloat16)
    result = decode.try_fused_router_gate_topk(
        state, hidden, SimpleNamespace(), SimpleNamespace(), None, None
    )
    assert result is None
    router_fn.assert_not_called()


def test_refresh_model_decode_scales_repacks_v4_only_when_w13_overwritten(monkeypatch):
    from vllm_iluvatar.model_executor.layers.fused_moe.experts import (
        ilu_ixmm_w4a8 as ixmm_w4a8,
    )

    pack_calls = []

    def fake_pack_op(logical: torch.Tensor) -> torch.Tensor:
        pack_calls.append(logical.shape)
        e, k, n = logical.shape
        # Deterministic reversible stand-in: pack with +1 offset on first byte
        # so NN and V4 bytes have distinct positional fingerprints.
        u = logical.to(torch.uint8)
        packed = ((u[..., 0::2] & 0x0F) | ((u[..., 1::2] & 0x0F) << 4)).view(torch.int8)
        packed = packed.clone()
        packed[:, 0, 0] = (packed[:, 0, 0].to(torch.int16) ^ 0x3A).to(torch.int8)
        return packed

    monkeypatch.setattr(ixmm_w4a8, "_load_ixmm_v4_ops", lambda: (Mock(), fake_pack_op))
    monkeypatch.setattr(
        ixmm_w4a8, "_nn_to_logical", lambda w: torch.cat([w, w], dim=-1)
    )

    # Allow CPU tensor in pack_w13_v4_inplace for unit testing without GPU.
    orig_pack = ixmm_w4a8.pack_w13_v4_inplace

    def cpu_pack(w, scale, *, chunk=4):
        orig_is_cuda = torch.Tensor.is_cuda
        monkeypatch.setattr(torch.Tensor, "is_cuda", property(lambda _s: True))
        try:
            return orig_pack(w, scale, chunk=chunk)
        finally:
            monkeypatch.setattr(torch.Tensor, "is_cuda", orig_is_cuda)

    monkeypatch.setattr(ixmm_w4a8, "pack_w13_v4_inplace", cpu_pack)

    layer = torch.nn.Module()
    w13 = torch.nn.Parameter(
        torch.randint(-7, 7, (2, 256, 128), dtype=torch.int8), requires_grad=False
    )
    w2 = torch.nn.Parameter(
        torch.zeros((2, 256, 128), dtype=torch.int8), requires_grad=False
    )
    w13_scale = torch.nn.Parameter(torch.ones((2, 1, 256)), requires_grad=False)
    w2_scale = torch.nn.Parameter(torch.ones((2, 1, 256)), requires_grad=False)
    layer.w13_weight = w13
    layer.w2_weight = w2
    layer.w13_weight_scale = w13_scale
    layer.w2_weight_scale = w2_scale
    bound = MoEWeights(
        MoEWeightSpec("ixmm_w4a8_nn", "NN", torch.int8),
        w13,
        w13_scale.reshape(2, 256).clone(),
        w2,
        w2_scale.reshape(2, 256).clone(),
    )
    compute = SimpleNamespace(
        weight_spec=MoEWeightSpec("ixmm_w4a8_nn", "NN", torch.int8)
    )
    assert cpu_pack(w13, bound.w13_weight_scale) is True
    assert len(pack_calls) == 1
    layer._ilu_ixmm_ll_state = decode.IxmmLLLayerState(
        SimpleNamespace(closed=False), compute, bound, v4_packed=True
    )

    try:
        # 1) Scale-only refresh must NOT re-pack w13_weight.
        layer.w13_weight_scale.fill_(3.0)
        decode.refresh_model_decode_scales(layer)
        assert len(pack_calls) == 1
        assert torch.all(bound.w13_weight_scale == 3.0)

        # 2) In-place w13 overwrite via copy_() triggers V4 re-pack.
        new_nn = torch.randint(-7, 7, (2, 256, 128), dtype=torch.int8)
        with torch.no_grad():
            layer.w13_weight.copy_(new_nn)
        decode.refresh_model_decode_scales(layer)
        assert len(pack_calls) == 2

        # 3) Raw w13.data.copy_() (no _version bump) is caught by fingerprint.
        new_nn2 = torch.randint(-7, 7, (2, 256, 128), dtype=torch.int8)
        layer.w13_weight.data.copy_(new_nn2)
        decode.refresh_model_decode_scales(layer)
        assert len(pack_calls) == 3
    finally:
        ixmm_w4a8.invalidate_v4_weight(w13)


def test_get_or_create_tp_team_uses_group_stage_without_barrier_deadlock(monkeypatch):
    # Case 1: Asymmetric nvshmem_host across ranks -> consistent None fallback.
    lib = SimpleNamespace(
        nvshmem_team_split_strided=Mock(return_value=0),
        nvshmemx_init_status=lambda: 2,
    )
    ops = SimpleNamespace(nvshmem_host=lambda: lib)
    cache = decode._IxmmLLGroupCache(ops=ops)
    group = SimpleNamespace(rank_in_group=0, world_size=4, cpu_group=object())
    monkeypatch.setattr(decode.dist, "is_initialized", lambda: True)
    monkeypatch.setattr(
        decode.dist,
        "all_gather_object",
        lambda out, val, **_kw: out.__setitem__(slice(None), [True, False, True, True]),
    )
    assert cache.get_or_create_tp_team(group, tp_size=2, is_cuda=True) is None
    lib.nvshmem_team_split_strided.assert_not_called()

    # Case 2: Partial-rank failure inside split raises _InconsistentCollective
    # (no barrier deadlock).
    def _fail_split(*_args):
        return -1

    lib_fail = SimpleNamespace(
        nvshmem_team_split_strided=_fail_split,
        nvshmemx_init_status=lambda: 2,
    )
    cache2 = decode._IxmmLLGroupCache(
        ops=SimpleNamespace(nvshmem_host=lambda: lib_fail)
    )
    votes_seq = iter(
        [
            [True, True, True, True],
            [
                "nvshmem_team_split_strided(first=0, size=2) returned -1",
                None,
                None,
                None,
            ],
        ]
    )
    monkeypatch.setattr(
        decode.dist,
        "all_gather_object",
        lambda out, val, **_kw: out.__setitem__(slice(None), next(votes_seq)),
    )
    with pytest.raises(decode._InconsistentCollective):
        cache2.get_or_create_tp_team(group, tp_size=2, is_cuda=True)

    # Case 3: All-rank failure on round 0 raises _WorkspaceUnavailable so
    # initialize() rolls back cleanly.
    votes_all_fail = iter(
        [
            [True, True, True, True],
            ["err", "err", "err", "err"],
        ]
    )
    monkeypatch.setattr(
        decode.dist,
        "all_gather_object",
        lambda out, val, **_kw: out.__setitem__(slice(None), next(votes_all_fail)),
    )
    with pytest.raises(decode._WorkspaceUnavailable):
        cache2.get_or_create_tp_team(group, tp_size=2, is_cuda=True)

    # Case 4: Failure on round > 0 (after round 0 created a team) raises
    # _InconsistentCollective and stops before entering further rounds.
    calls: list[int] = []

    def _split_second_fails(_world, start_pe, _stride, _size, _cfg, _mask, out_team):
        calls.append(start_pe)
        if start_pe == 0:
            out_team._obj.value = 7
            return 0
        return -1

    lib_r2 = SimpleNamespace(
        nvshmem_team_split_strided=_split_second_fails,
        nvshmemx_init_status=lambda: 2,
    )
    cache3 = decode._IxmmLLGroupCache(ops=SimpleNamespace(nvshmem_host=lambda: lib_r2))
    votes_r2 = iter(
        [
            [True, True, True, True],
            [None, None, None, None],
            ["err", "err", "err", "err"],
        ]
    )
    monkeypatch.setattr(
        decode.dist,
        "all_gather_object",
        lambda out, val, **_kw: out.__setitem__(slice(None), next(votes_r2)),
    )
    with pytest.raises(decode._InconsistentCollective):
        cache3.get_or_create_tp_team(group, tp_size=2, is_cuda=True)
    assert calls == [0, 2]


def test_initialize_symmetric_warms_up_tp_join_before_capture(monkeypatch):
    spec = decode.IxmmLLShapeSpec(
        local_experts=2, ep_size=4, hidden_size=512, intermediate_size=256, top_k=2
    )
    join_calls = []

    def _fake_tp_join(routed, shared, chunks, out, ws, **kwargs):
        join_calls.append(
            (
                tuple(routed.shape),
                tuple(shared.shape),
                list(chunks),
                tuple(out.shape),
                kwargs,
            )
        )

    ops = _mock_ixmm_ops()
    ops.tp_join = Mock(side_effect=_fake_tp_join)
    cache = decode._IxmmLLGroupCache(ops=ops, shmem_initialized=True)
    monkeypatch.setattr(cache, "get_or_create_tp_team", lambda *_a, **_kw: 5)
    runtime = decode.IxmmLLRuntime(cache, spec, (4,))
    runtime.tp_size = 2
    runtime.tp_workspace_bytes = 4096
    group = SimpleNamespace(rank_in_group=0, world_size=4, cpu_group=object())
    monkeypatch.setattr(decode.dist, "is_initialized", lambda: False)
    monkeypatch.setattr(decode.dist, "barrier", lambda **_kw: None)
    assert runtime.initialize(torch.device("cpu"), group) is True
    assert len(join_calls) == 1
    assert join_calls[0] == (
        (1, 512),
        (2, 512),
        [1, 1],
        (2, 512),
        {"router_scale": 1.0, "shared_scale": 1.0, "team": 5},
    )


def test_ixinfer_run_batched_uses_direct_v4_fc1_without_v4_to_nn(monkeypatch):
    from vllm_iluvatar.model_executor.layers.fused_moe.experts import (
        ilu_ixinfer_w4a8 as ixinfer_mod,
    )

    compute = make_moe_compute(
        MoEComputeConfig(
            hidden=256, intermediate=256, local_num_experts=2, global_num_experts=4
        ),
        MoEComputeSelection("ixinfer_w4a8", "NN", "ivcore11"),
    )
    w13 = torch.zeros((2, 256, 256), dtype=torch.int8)
    w13_s = torch.ones((2, 512), dtype=torch.float32)
    w2 = torch.zeros((2, 256, 128), dtype=torch.int8)
    w2_s = torch.ones((2, 1, 256), dtype=torch.float32)
    weights = MoEWeights(compute.weight_spec, w13, w13_s, w2, w2_s)

    v4_calls = []
    monkeypatch.setattr(ixinfer_mod, "is_v4_weight", lambda w: w is w13)
    monkeypatch.setattr(ixinfer_mod, "get_v4_weight_scale", lambda _w: w13_s)
    monkeypatch.setattr(
        ixinfer_mod,
        "v4_to_nn",
        Mock(side_effect=AssertionError("v4_to_nn must not be called in run_batched")),
    )
    monkeypatch.setattr(
        ixinfer_mod,
        "v4_fc1",
        lambda x, w, sx, sw, layout, out: (v4_calls.append(layout.tolist()), out)[1],
    )
    monkeypatch.setattr(
        ixinfer_mod.ops,
        "moe_make_padded_dense_tokens_per_experts",
        lambda counts, cap: torch.zeros((5,), dtype=torch.uint32),
    )
    monkeypatch.setattr(
        ixinfer_mod.ops,
        "moe_group_gemv_swiglu_quant",
        lambda input, **_kw: (
            torch.zeros((input.shape[0], 256), dtype=torch.int8),
            torch.ones((input.shape[0],), dtype=torch.float32),
        ),
    )
    monkeypatch.setattr(compute, "gemm", lambda *_a, **_kw: None)

    x = torch.zeros((2, 4, 256), dtype=torch.int8)
    scale = torch.ones((2, 4), dtype=torch.float32)
    counts = torch.tensor([2, 1], dtype=torch.int32)
    out = torch.zeros((2, 4, 256), dtype=torch.bfloat16)
    ws = SimpleNamespace(release=Mock(), get=Mock())
    compute.run_batched(x, weights, scale, counts, output=out, workspace=ws)
    assert v4_calls == [[[0, 2], [4, 5]]]


def test_try_fused_router_gate_topk_guards_alignment_router_and_scale(monkeypatch):
    from vllm.model_executor.layers.fused_moe.router.fused_topk_bias_router import (
        FusedTopKBiasRouter,
    )
    from vllm.model_executor.layers.fused_moe.router.fused_topk_router import (
        FusedTopKRouter,
    )
    from vllm.model_executor.layers.fused_moe.router.grouped_topk_router import (
        GroupedTopKRouter,
    )
    from vllm.model_executor.layers.fused_moe.router.zero_expert_router import (
        ZeroExpertRouter,
    )

    class _FakeCudaTensor:
        def __init__(self, shape, dtype, *, ptr=64, device=None):
            self.shape = shape
            self.ndim = len(shape)
            self.dtype = dtype
            self.is_cuda = True
            self.device = torch.device("cpu") if device is None else device
            self._ptr = ptr
            self.data = self

        def is_contiguous(self):
            return True

        def data_ptr(self):
            return self._ptr

        def numel(self):
            n = 1
            for s in self.shape:
                n *= s
            return n

        def __getitem__(self, item):
            return self

    monkeypatch.setenv("VLLM_ILU_FUSED_ROUTER_GATE_TOPK", "1")
    router_fn = Mock()

    def _make_state(cuda_arch="ivcore11", output_scale=1.0, top_k=2, hidden_size=64):
        runtime = SimpleNamespace(
            ops=SimpleNamespace(router_gate_topk=router_fn, cuda_arch=cuda_arch),
            router_workspace=_FakeCudaTensor((256,), torch.uint8),
            router_weights=_FakeCudaTensor((4, top_k), torch.float32),
            router_ids=_FakeCudaTensor((4, top_k), torch.int32),
            router_max_tokens=4,
            spec=SimpleNamespace(
                local_experts=4, ep_size=2, hidden_size=hidden_size, top_k=top_k
            ),
        )
        return decode.IxmmLLLayerState(
            runtime, SimpleNamespace(output_scale=output_scale), SimpleNamespace()
        )

    def _make_bias_router(**overrides):
        r = object.__new__(FusedTopKBiasRouter)
        r.top_k = 2
        r.scoring_func = "sigmoid"
        r.routed_scaling_factor = 1.0
        r.renormalize = True
        r.e_score_correction_bias = None
        r.bias_vl = None
        r.image_sentinel_lo = 0
        r.eplb_state = None
        r.capture_fn = None
        r.num_fused_shared_experts = 0
        r._hash_indices_table = None
        for k, v in overrides.items():
            setattr(r, k, v)
        return r

    hidden = _FakeCudaTensor((2, 64), torch.bfloat16, ptr=128)
    gate = SimpleNamespace(
        weight=_FakeCudaTensor((8, 64), torch.bfloat16, ptr=128), bias=None
    )
    runner = SimpleNamespace(
        _fse_fuse_gate=False,
        routed_experts=SimpleNamespace(custom_routing_function=None),
    )

    # Control: valid aligned ivcore11 call succeeds.
    assert (
        decode.try_fused_router_gate_topk(
            _make_state(), hidden, gate, _make_bias_router(), None, None, runner=runner
        )
        is not None
    )
    assert router_fn.call_count == 1

    # 16B-aligned but non-64B-aligned rejected on ivcore11, allowed on ivcore30.
    router_fn.reset_mock()
    misaligned = _FakeCudaTensor((2, 64), torch.bfloat16, ptr=16)
    assert (
        decode.try_fused_router_gate_topk(
            _make_state(cuda_arch="ivcore11"),
            misaligned,
            gate,
            _make_bias_router(),
            None,
            None,
            runner=runner,
        )
        is None
    )
    assert (
        decode.try_fused_router_gate_topk(
            _make_state(cuda_arch="ivcore30"),
            misaligned,
            gate,
            _make_bias_router(),
            None,
            None,
            runner=runner,
        )
        is not None
    )
    assert (
        decode.try_fused_router_gate_topk(
            _make_state(cuda_arch="ivcore30"),
            _FakeCudaTensor((2, 64), torch.bfloat16, ptr=2),
            gate,
            _make_bias_router(),
            None,
            None,
            runner=runner,
        )
        is None
    )

    # GroupedTopKRouter with >1 groups rejected; degenerate (1, 1) allowed.
    grouped = object.__new__(GroupedTopKRouter)
    grouped.top_k = 2
    grouped.num_expert_group = 8
    grouped.topk_group = 2
    grouped.scoring_func = "sigmoid"
    grouped.routed_scaling_factor = 1.0
    grouped.renormalize = True
    grouped.e_score_correction_bias = None
    grouped.eplb_state = None
    grouped.capture_fn = None
    grouped.num_fused_shared_experts = 0
    assert (
        decode.try_fused_router_gate_topk(
            _make_state(), hidden, gate, grouped, None, None, runner=runner
        )
        is None
    )
    grouped.num_expert_group = 1
    grouped.topk_group = 1
    assert (
        decode.try_fused_router_gate_topk(
            _make_state(), hidden, gate, grouped, None, None, runner=runner
        )
        is not None
    )

    # FusedTopKRouter allowed; ZeroExpertRouter / custom / EPLB / FSE rejected.
    plain = object.__new__(FusedTopKRouter)
    plain.top_k = 2
    plain.scoring_func = "softmax"
    plain.renormalize = True
    plain.eplb_state = None
    assert (
        decode.try_fused_router_gate_topk(
            _make_state(), hidden, gate, plain, None, None, runner=runner
        )
        is not None
    )
    zero_r = object.__new__(ZeroExpertRouter)
    zero_r.top_k = 2
    zero_r.scoring_func = "softmax"
    assert (
        decode.try_fused_router_gate_topk(
            _make_state(), hidden, gate, zero_r, None, None, runner=runner
        )
        is None
    )
    for bad_router in (
        _make_bias_router(eplb_state=object()),
        _make_bias_router(capture_fn=lambda *a: None),
        _make_bias_router(num_fused_shared_experts=1),
        _make_bias_router(top_k=4),
        _make_bias_router(apply_routed_scale_to_output=True),
    ):
        assert (
            decode.try_fused_router_gate_topk(
                _make_state(), hidden, gate, bad_router, None, None, runner=runner
            )
            is None
        )
    assert (
        decode.try_fused_router_gate_topk(
            _make_state(),
            hidden,
            gate,
            _make_bias_router(),
            None,
            None,
            runner=SimpleNamespace(
                _fse_fuse_gate=True,
                routed_experts=SimpleNamespace(custom_routing_function=None),
            ),
        )
        is None
    )
    assert (
        decode.try_fused_router_gate_topk(
            _make_state(),
            hidden,
            gate,
            _make_bias_router(),
            None,
            None,
            runner=SimpleNamespace(
                _fse_fuse_gate=False,
                routed_experts=SimpleNamespace(custom_routing_function=lambda *a: None),
            ),
        )
        is None
    )

    # Double-scaling rejected; output-side-only scaling (router_scale == 1.0) allowed.
    assert (
        decode.try_fused_router_gate_topk(
            _make_state(output_scale=2.5),
            hidden,
            gate,
            _make_bias_router(routed_scaling_factor=2.5),
            None,
            None,
            runner=runner,
        )
        is None
    )
    router_fn.reset_mock()
    assert (
        decode.try_fused_router_gate_topk(
            _make_state(output_scale=2.5),
            hidden,
            gate,
            _make_bias_router(routed_scaling_factor=1.0),
            None,
            None,
            runner=runner,
        )
        is not None
    )
    assert router_fn.call_args.kwargs["routed_scaling_factor"] == 1.0


def test_ensure_shmem_distinguishes_same_hostname_nodes_via_boot_id(monkeypatch):
    monkeypatch.delenv("NVSHMEM_REMOTE_TRANSPORT", raising=False)
    monkeypatch.delenv("NVSHMEM_BOOTSTRAP_UID_SOCK_IFNAME", raising=False)
    monkeypatch.setattr(decode.dist, "is_initialized", lambda: True)
    monkeypatch.setattr(
        decode.dist,
        "all_gather_object",
        lambda out, val, **_kw: out.__setitem__(
            slice(None),
            [("boot-uuid-1", "powerone")] * 4 + [("boot-uuid-2", "powerone")] * 4,
        ),
    )
    ops = SimpleNamespace(
        shmem_get_uid=Mock(side_effect=AssertionError("must not call shmem_get_uid")),
        shmem_init=Mock(side_effect=AssertionError("must not call shmem_init")),
        uid_size=64,
    )
    cache = decode._IxmmLLGroupCache(ops=ops)
    group = SimpleNamespace(rank_in_group=0, world_size=8, cpu_group=object())
    assert cache.ensure_shmem(group) is False
    assert cache.shmem_failed is True
    assert "NVSHMEM_REMOTE_TRANSPORT" not in os.environ
    assert "NVSHMEM_BOOTSTRAP_UID_SOCK_IFNAME" not in os.environ

    # Fallback when boot_id path cannot be read.
    monkeypatch.setattr(decode, "_BOOT_ID_PATH", "/nonexistent/boot_id")
    monkeypatch.setattr(decode.socket, "gethostname", lambda: "node-fallback")
    assert decode._host_identity() == (None, "node-fallback")


def test_select_ixmm_ll_decode_skips_when_shared_experts_missing(monkeypatch):
    routed = SimpleNamespace()
    state = decode.IxmmLLLayerState(
        SimpleNamespace(capacity_for=lambda _n: 4, logged_capture_sizes=set()),
        SimpleNamespace(),
        SimpleNamespace(),
    )
    setattr(routed, decode._LAYER_STATE_ATTR, state)
    owner = SimpleNamespace(
        experts=SimpleNamespace(routed_experts=routed, shared_experts=None),
        _is_all_ranks_decode_only=lambda: True,
    )
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: True)
    hidden = torch.zeros((2, 64), dtype=torch.bfloat16)
    assert decode.select_ixmm_ll_decode(owner, hidden, 2) is None


def test_tp_join_falls_back_cleanly_when_world_pairs_disabled_without_tp_team(
    monkeypatch,
):
    spec = decode.IxmmLLShapeSpec(
        local_experts=2, ep_size=4, hidden_size=512, intermediate_size=256, top_k=2
    )
    ops = _mock_ixmm_ops()
    ops.nvshmem_host = lambda: None
    ops.tp_join = Mock(side_effect=AssertionError("must not call tp_join"))
    cache = decode._IxmmLLGroupCache(ops=ops, shmem_initialized=True)
    monkeypatch.setattr(cache, "get_or_create_tp_team", lambda *_a, **_kw: None)
    monkeypatch.setenv("VLLM_ILU_DISABLE_DEEPEP", "1")
    monkeypatch.setenv("VLLM_ILU_LL_FUSED_AG_AR", "1")
    monkeypatch.setenv(decode._WORLD_PAIRS_ENV, "0")

    runtime = decode.IxmmLLRuntime(cache, spec, (4,))
    ep_group = SimpleNamespace(
        rank_in_group=0, world_size=4, ranks=[0, 1, 2, 3], cpu_group=object()
    )
    tp_group = SimpleNamespace(world_size=2, ranks=[0, 1])
    runtime.plan_tp_join(ep_group, tp_group)
    assert runtime.tp_workspace_bytes == 4096

    monkeypatch.setattr(decode.dist, "is_initialized", lambda: False)
    monkeypatch.setattr(decode.dist, "barrier", lambda **_kw: None)
    assert runtime.initialize(torch.device("cpu"), ep_group) is True
    assert runtime.tp_workspace is None
    assert runtime.tp_workspace_bytes == 0
    assert runtime.tp_out is None
    ops.tp_join.assert_not_called()

    # Without nvshmem_host and WORLD_PAIRS=0, plan_tp_join skips fused join
    # directly rather than raising.
    ops_no_host = _mock_ixmm_ops()
    ops_no_host.nvshmem_host = None
    runtime2 = decode.IxmmLLRuntime(
        decode._IxmmLLGroupCache(ops=ops_no_host, shmem_initialized=True), spec, (4,)
    )
    runtime2.plan_tp_join(ep_group, tp_group)
    assert runtime2.tp_workspace_bytes == 0


def test_pack_w13_v4_inplace_rejects_upstream_upper_bounds(monkeypatch):
    from vllm_iluvatar.model_executor.layers.fused_moe.experts import (
        ilu_ixmm_w4a8 as w4a8,
    )

    monkeypatch.setattr(w4a8, "_load_ixmm_v4_ops", lambda: (Mock(), Mock()))

    class _FakeCudaWeight:
        def __init__(self, shape):
            self.shape = shape
            self.ndim = len(shape)
            self.dtype = torch.int8
            self.is_cuda = True

        def is_contiguous(self):
            return True

    for bad_shape in (
        (0, 256, 128),
        (w4a8._V4_MAX_EXPERTS + 1, 256, 128),
        (2, w4a8._V4_MAX_K + 64, 128),
        (2, 256, 0),
        (2, w4a8._V4_MAX_K, 65536),  # k * (n // 2) > UINT32_MAX
    ):
        assert w4a8.pack_w13_v4_inplace(_FakeCudaWeight(bad_shape), None) is False


@requires_cuda
def test_activation_swigluoai_format0_uninterleave_matches_torch_reference():
    import ixformer.inference.functions as ixf_ops

    torch.manual_seed(0)
    hidden = 256
    x = torch.randn(4, 2 * hidden, device="cuda", dtype=torch.bfloat16)
    out = torch.empty(4, hidden, device="cuda", dtype=torch.int8)
    scales = torch.empty(4, device="cuda", dtype=torch.float32)
    ref_out = torch.empty_like(out)
    ref_scales = torch.empty_like(scales)
    kwargs = dict(
        input=x,
        output_format=0,
        uninterleave=True,
        alpha=1.702,
        beta=1.0,
        limit=7.0,
    )
    ixf_ops.activation_swigluoai_dynamic_scaled_int8(
        **kwargs, i8_output=out, output_scales=scales, backend="ixformer_native"
    )
    ixf_ops.activation_swigluoai_dynamic_scaled_int8(
        **kwargs,
        i8_output=ref_out,
        output_scales=ref_scales,
        backend="torch",
    )
    torch.testing.assert_close(scales, ref_scales, atol=1e-5, rtol=1e-5)
    assert (out.int() - ref_out.int()).abs().max().item() <= 1
