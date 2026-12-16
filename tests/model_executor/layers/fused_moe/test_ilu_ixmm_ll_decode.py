# SPDX-License-Identifier: Apache-2.0
"""Unit tests for graph-scoped IXMM low-latency MoE decode and fused TP combine."""

from __future__ import annotations

import datetime
import os
import socket
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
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


def _gloo_asymmetric_layer_worker(rank: int, port: int) -> None:
    os.environ["VLLM_ILU_V41_IXMM_LL_DECODE"] = "1"
    os.environ["VLLM_ILU_DISABLE_DEEPEP"] = "0"
    store = dist.TCPStore(
        host_name="127.0.0.1",
        port=port,
        world_size=2,
        is_master=(rank == 0),
        timeout=datetime.timedelta(seconds=5),
    )
    dist.init_process_group(
        backend="gloo",
        store=store,
        rank=rank,
        world_size=2,
        timeout=datetime.timedelta(seconds=5),
    )
    try:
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

        with (
            pytest.MonkeyPatch.context() as mp_ctx,
        ):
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
    finally:
        dist.destroy_process_group()


def test_asymmetric_layer_error_across_gloo_ranks_does_not_deadlock():
    port = _free_tcp_port()
    mp.spawn(_gloo_asymmetric_layer_worker, args=(port,), nprocs=2, join=True)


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
        buf.natural,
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


def _gloo_missing_swiglu_symbol_worker(rank: int, port: int) -> None:
    import vllm_iluvatar.model_executor.layers.fused_moe.experts.ilu_ixmm_w4a8 as w4a8_mod

    os.environ["VLLM_ILU_V41_IXMM_LL_DECODE"] = "1"
    os.environ["VLLM_ILU_DISABLE_DEEPEP"] = "0"
    store = dist.TCPStore(
        host_name="127.0.0.1",
        port=port,
        world_size=2,
        is_master=(rank == 0),
        timeout=datetime.timedelta(seconds=5),
    )
    dist.init_process_group(
        backend="gloo",
        store=store,
        rank=rank,
        world_size=2,
        timeout=datetime.timedelta(seconds=5),
    )
    try:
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
            mp_ctx.setattr(decode, "_tail_pad_guard_error", lambda: None)
            mp_ctx.setattr(decode, "_load_ixmm_ops", lambda: mock_ops)
            mp_ctx.setattr(decode.IxmmLLRuntime, "initialize", lambda self, *_a: True)
            mp_ctx.setattr(w4a8_mod, "_load_ixmm_graph_group_gemm", lambda: Mock())

            # Case 1: only rank 1 lacks ops.moe_group_gemm_swiglu_quant (AttributeError).
            if rank == 1:
                mp_ctx.delattr(
                    w4a8_mod.ops, "moe_group_gemm_swiglu_quant", raising=False
                )
            else:
                mp_ctx.setattr(
                    w4a8_mod.ops, "moe_group_gemm_swiglu_quant", valid_swiglu
                )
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
    finally:
        dist.destroy_process_group()


def test_missing_swiglu_symbol_on_one_gloo_rank_votes_cleanly():
    port = _free_tcp_port()
    mp.spawn(_gloo_missing_swiglu_symbol_worker, args=(port,), nprocs=2, join=True)


def _gloo_disabled_switch_worker(rank: int, port: int, rank1_enabled: bool) -> None:
    os.environ["VLLM_ILU_V41_IXMM_LL_DECODE"] = (
        "1" if (rank == 1 and rank1_enabled) else "0"
    )
    os.environ["VLLM_ILU_DISABLE_DEEPEP"] = "0"
    store = dist.TCPStore(
        host_name="127.0.0.1",
        port=port,
        world_size=2,
        is_master=(rank == 0),
        timeout=datetime.timedelta(seconds=5),
    )
    dist.init_process_group(
        backend="gloo",
        store=store,
        rank=rank,
        world_size=2,
        timeout=datetime.timedelta(seconds=5),
    )
    try:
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
    finally:
        dist.destroy_process_group()


@pytest.mark.parametrize("rank1_enabled", [False, True])
def test_disabled_switch_confirms_once_per_ep_group_without_weight_prep(rank1_enabled):
    port = _free_tcp_port()
    mp.spawn(
        _gloo_disabled_switch_worker,
        args=(port, rank1_enabled),
        nprocs=2,
        join=True,
    )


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


def _gloo_weight_prep_failure_worker(rank: int, port: int) -> None:
    os.environ["VLLM_ILU_V41_IXMM_LL_DECODE"] = "1"
    os.environ["VLLM_ILU_DISABLE_DEEPEP"] = "0"
    store = dist.TCPStore(
        host_name="127.0.0.1",
        port=port,
        world_size=2,
        is_master=(rank == 0),
        timeout=datetime.timedelta(seconds=5),
    )
    dist.init_process_group(
        backend="gloo",
        store=store,
        rank=rank,
        world_size=2,
        timeout=datetime.timedelta(seconds=5),
    )
    try:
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
    finally:
        dist.destroy_process_group()


def test_weight_prep_oom_on_one_gloo_rank_falls_back_without_deadlock():
    port = _free_tcp_port()
    mp.spawn(_gloo_weight_prep_failure_worker, args=(port,), nprocs=2, join=True)


def _gloo_local_workspace_oom_worker(rank: int, port: int) -> None:
    os.environ["VLLM_ILU_V41_IXMM_LL_DECODE"] = "1"
    os.environ["VLLM_ILU_DISABLE_DEEPEP"] = "0"
    store = dist.TCPStore(
        host_name="127.0.0.1",
        port=port,
        world_size=2,
        is_master=(rank == 0),
        timeout=datetime.timedelta(seconds=5),
    )
    dist.init_process_group(
        backend="gloo",
        store=store,
        rank=rank,
        world_size=2,
        timeout=datetime.timedelta(seconds=5),
    )
    try:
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
                        raise torch.OutOfMemoryError(
                            "simulated bucket out OOM on rank 1"
                        )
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
    finally:
        dist.destroy_process_group()


def test_local_workspace_oom_on_one_gloo_rank_skips_shmem_alloc():
    port = _free_tcp_port()
    mp.spawn(_gloo_local_workspace_oom_worker, args=(port,), nprocs=2, join=True)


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


@pytest.mark.parametrize(
    "model_type, expected",
    [("deepseek_v41", True), ("deepseek_v41_text", True), ("llama", False)],
)
def test_worker_prepares_decode_for_v41_model_types(monkeypatch, model_type, expected):
    import vllm.distributed
    import vllm.envs
    from vllm.v1.worker.gpu_worker import Worker

    model = torch.nn.Module()
    worker = _decode_worker(model, model_type)
    monkeypatch.setattr(Worker, "load_model", lambda self: None)
    monkeypatch.setattr(vllm.envs, "VLLM_ILU_DP_VOCAB_GROUP_SIZE", 0, raising=False)
    ep_group, tp_group = object(), object()
    monkeypatch.setattr(vllm.distributed, "get_ep_group", lambda: ep_group)
    monkeypatch.setattr(vllm.distributed, "get_tp_group", lambda: tp_group)
    prepare = Mock()
    monkeypatch.setattr(decode, "prepare_model_decode", prepare)
    worker.load_model()
    if expected:
        prepare.assert_called_once_with(model, ep_group, tp_group)
    else:
        prepare.assert_not_called()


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
