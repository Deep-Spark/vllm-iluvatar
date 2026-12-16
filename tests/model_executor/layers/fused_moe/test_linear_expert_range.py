# SPDX-License-Identifier: Apache-2.0
"""Unit tests for linear EP expert range calculation and rank_in_group handling."""

from __future__ import annotations

from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
import torch
from vllm.model_executor.layers.fused_moe.expert_map_manager import (
    determine_expert_map,
)

from vllm_iluvatar.model_executor.layers.fused_moe import (
    linear_expert_range,
    local_expert_range,
)
from vllm_iluvatar.model_executor.layers.fused_moe.experts.ilu_compute_backend import (
    MoEComputeBackend,
    MoEComputeConfig,
)
from vllm_iluvatar.model_executor.layers.quantization.common.moe_compute_binding import (
    MoEComputeBindingMixin,
)


@pytest.mark.parametrize(
    ("num_experts", "ep_size"),
    [
        (128, 1),
        (384, 16),
        (128, 16),
        (384, 24),
        (384, 32),
        (128, 24),  # DeepSeek-V4.1 Draft on EP24: 8 ranks get 6, 16 ranks get 5
        (3, 2),
        (10, 3),
        (17, 5),
    ],
)
def test_linear_expert_range_matches_vllm_determine_expert_map(num_experts, ep_size):
    covered: list[int] = []
    for ep_rank in range(ep_size):
        local_n, expert_map, _ = determine_expert_map(
            ep_size=ep_size,
            ep_rank=ep_rank,
            global_num_experts=num_experts,
            expert_placement_strategy="linear",
        )
        start, end = linear_expert_range(num_experts, ep_size, ep_rank)
        assert end - start == local_n
        covered.extend(range(start, end))
        if expert_map is not None:
            expected = torch.full((num_experts,), -1, dtype=torch.int32)
            expected[start:end] = torch.arange(local_n, dtype=torch.int32)
            assert torch.equal(expert_map, expected)
    assert covered == list(range(num_experts))


@pytest.mark.parametrize(
    ("num_experts", "ep_size", "ep_rank"),
    [
        (-1, 2, 0),
        (128, 0, 0),
        (128, -4, 0),
        (128, 24, -1),
        (128, 24, 24),
    ],
)
def test_linear_expert_range_rejects_invalid_args(num_experts, ep_size, ep_rank):
    with pytest.raises(ValueError):
        linear_expert_range(num_experts, ep_size, ep_rank)


def test_local_expert_range_uses_linear_when_ep_size_known_and_falls_back():
    # Rank 8 on 128 experts / EP24 owns [48, 53), NOT [40, 45).
    assert local_expert_range(128, 5, ep_rank=8, ep_size=24) == (48, 53)
    # Minimal stubs without ep_size or with non-int mocks keep stride fallback.
    assert local_expert_range(16, 4, ep_rank=2, ep_size=None) == (8, 12)
    assert local_expert_range(16, 4, ep_rank=2, ep_size=MagicMock()) == (8, 12)
    assert local_expert_range(16, 4, ep_rank=2, ep_size=True) == (8, 12)


class _DummyBackend(MoEComputeBackend):
    name = "dummy"
    supported_layouts = {"ivcore11": ("NN",)}
    weight_specs = {}
    priority = 0

    def run_standard(self, *args, **kwargs):
        raise NotImplementedError

    def run_batched(self, *args, **kwargs):
        raise NotImplementedError


def test_compute_config_and_backend_local_range_non_divisible():
    class _Binding(MoEComputeBindingMixin):
        compute_source = "MXFP4"

    binding = _Binding()
    layer = SimpleNamespace(
        moe_config=SimpleNamespace(
            hidden_dim=5120,
            intermediate_size_per_partition=2304,
            ep_rank=8,
            ep_size=24,
        ),
        local_num_experts=5,
        global_num_experts=128,
        activation=SimpleNamespace(value="silu"),
        apply_router_weight_on_input=False,
    )
    cfg = binding._compute_config(layer)
    assert cfg.ep_rank == 8
    assert cfg.ep_size == 24

    backend = _DummyBackend.__new__(_DummyBackend)
    backend.config = cfg
    backend.local_num_experts = cfg.local_num_experts
    backend.global_num_experts = cfg.global_num_experts

    _, expert_map, _ = determine_expert_map(24, 8, 128, "linear")
    assert backend.local_range(expert_map) == (48, 53)
    assert backend.local_range(None) == (0, 5)

    # Stub without ep_size still builds MoEComputeConfig cleanly.
    stub_layer = SimpleNamespace(
        moe_config=SimpleNamespace(
            hidden_dim=256,
            intermediate_size_per_partition=256,
            ep_rank=1,
        ),
        local_num_experts=2,
        global_num_experts=4,
        activation="silu",
        apply_router_weight_on_input=False,
    )
    stub_cfg = binding._compute_config(stub_layer)
    assert stub_cfg.ep_size is None
    assert MoEComputeConfig(256, 256, 2, 4).ep_size is None


def test_standard_experts_w4a8_uses_linear_range_and_stage_local_rank(monkeypatch):
    from vllm_iluvatar.model_executor.layers.quantization.compressed_tensors.compressed_tensors_moe import (  # noqa: E501
        ilu_moe_standard_experts_w4a8 as std_w4a8,
    )

    recorded: dict[str, int] = {}

    def fake_index_ep(**kwargs):
        recorded["start"] = kwargs["start_expert_id"]
        recorded["end"] = kwargs["end_expert_id"]
        return (
            torch.empty(0, dtype=torch.int32),
            torch.empty(0, dtype=torch.int32),
            torch.zeros(5, dtype=torch.int32),
            torch.zeros(5, dtype=torch.int32),
            0,
        )

    monkeypatch.setattr(
        std_w4a8,
        "ixff",
        SimpleNamespace(moe_compute_token_index_ep=fake_index_ep),
    )
    # Poison global rank so relying on get_ep_group().rank would fail immediately.
    monkeypatch.setattr(
        std_w4a8,
        "get_ep_group",
        lambda: SimpleNamespace(rank=999, rank_in_group=8, world_size=24),
    )

    experts = std_w4a8.IluMoEStandardExpertsW4A8.__new__(
        std_w4a8.IluMoEStandardExpertsW4A8
    )
    experts.local_num_experts = 5
    experts.moe_config = SimpleNamespace(ep_rank=8, ep_size=24)

    hidden = torch.zeros(2, 16, dtype=torch.bfloat16)
    ids = torch.zeros(2, 3, dtype=torch.int32)
    weights = torch.ones(2, 3, dtype=torch.float32)
    out = experts.apply(
        output=torch.empty_like(hidden),
        hidden_states=hidden,
        w1=None,
        w2=None,
        topk_weights=weights,
        topk_ids=ids,
        activation=None,
        global_num_experts=128,
        expert_map=None,
        a1q_scale=None,
        a2_scale=None,
        workspace13=None,
        workspace2=None,
    )
    assert recorded == {"start": 48, "end": 53}
    assert torch.equal(out, torch.zeros_like(hidden))

    # Fallback without moe_config must still use rank_in_group (not global rank).
    del experts.moe_config
    recorded.clear()
    experts.apply(
        output=torch.empty_like(hidden),
        hidden_states=hidden,
        w1=None,
        w2=None,
        topk_weights=weights,
        topk_ids=ids,
        activation=None,
        global_num_experts=128,
        expert_map=None,
        a1q_scale=None,
        a2_scale=None,
        workspace13=None,
        workspace2=None,
    )
    assert recorded == {"start": 48, "end": 53}


def test_compressed_tensors_w4a8_ep_uses_linear_range(monkeypatch):
    from vllm_iluvatar.model_executor.layers.quantization.compressed_tensors.compressed_tensors_moe import (  # noqa: E501
        ilu_compressed_tensors_moe_w4a8_int8 as w4a8_moe,
    )

    recorded: dict[str, int] = {}

    def fake_index_ep(**kwargs):
        recorded["start"] = kwargs["start_expert_id"]
        recorded["end"] = kwargs["end_expert_id"]
        return (
            torch.empty(0, dtype=torch.int32),
            torch.empty(0, dtype=torch.int32),
            torch.zeros(5, dtype=torch.int32),
            torch.zeros(5, dtype=torch.int32),
            0,
        )

    monkeypatch.setattr(
        w4a8_moe,
        "ixfops",
        SimpleNamespace(moe_compute_token_index_ep=fake_index_ep),
    )

    method = w4a8_moe.IluCompressedTensorsW4A8Int8MoEMethod.__new__(
        w4a8_moe.IluCompressedTensorsW4A8Int8MoEMethod
    )
    method.version = 2
    method.group_size = -1
    method.gemm_format = "NN"
    method.gemm1_info = SimpleNamespace(format_str="NN")
    method.gemm2_info = SimpleNamespace(format_str="NN")
    layer = SimpleNamespace(
        moe_config=SimpleNamespace(ep_rank=8, ep_size=24),
        local_num_experts=5,
        global_num_experts=128,
        top_k=3,
    )
    hidden = torch.zeros(2, 16, dtype=torch.bfloat16)
    out = method._apply_ep(
        layer,
        hidden,
        torch.ones(2, 3, dtype=torch.float32),
        torch.zeros(2, 3, dtype=torch.int32),
        None,
        run_decode=False,
    )
    assert recorded == {"start": 48, "end": 53}
    assert torch.equal(out, torch.zeros_like(hidden))


def test_w4a8_nn_experts_and_fused_moe_use_linear_range(monkeypatch):
    from vllm_iluvatar.model_executor.layers.fused_moe import fused_moe
    from vllm_iluvatar.model_executor.layers.quantization.backends.w4a8 import (
        nn_experts as nn,
    )

    class _Stop(Exception):
        pass

    seen_nn: dict[str, int] = {}

    def fake_packed(**kwargs):
        seen_nn["start"] = kwargs["start_expert_id"]
        seen_nn["end"] = kwargs["end_expert_id"]
        raise _Stop

    monkeypatch.setattr(nn.ixff, "moe_compute_token_index_ep_packed", fake_packed)
    experts = nn.IluMoEStandardExpertsW4A8NN.__new__(nn.IluMoEStandardExpertsW4A8NN)
    experts.group_size = -1
    experts.w13_input_scale = None
    experts.local_num_experts = 5
    experts.moe_config = SimpleNamespace(ep_rank=8, ep_size=24)
    hidden = torch.zeros(2, 16, dtype=torch.bfloat16)
    with pytest.raises(_Stop):
        experts._apply_nn(
            hidden,
            hidden,
            None,
            None,
            torch.ones(2, 3),
            torch.zeros(2, 3, dtype=torch.int32),
            None,
            128,
        )
    assert seen_nn == {"start": 48, "end": 53}

    seen_tn: dict[str, int] = {}

    def fake_tn_index_ep(**kwargs):
        seen_tn["start"] = kwargs["start_expert_id"]
        seen_tn["end"] = kwargs["end_expert_id"]
        return (
            torch.empty(0, dtype=torch.int32),
            torch.empty(0, dtype=torch.int32),
            torch.zeros(5, dtype=torch.int32),
            torch.zeros(5, dtype=torch.int32),
            0,
        )

    monkeypatch.setattr(
        fused_moe,
        "get_forward_context",
        lambda: SimpleNamespace(attn_metadata=None),
    )
    monkeypatch.setattr(
        fused_moe,
        "get_ep_group",
        lambda: SimpleNamespace(rank=999, rank_in_group=8, world_size=24),
    )
    monkeypatch.setattr(
        fused_moe,
        "ixfops",
        SimpleNamespace(moe_compute_token_index_ep=fake_tn_index_ep),
    )
    _, expert_map, _ = determine_expert_map(24, 8, 128, "linear")
    out = fused_moe._fused_experts_tn(
        hidden,
        torch.zeros(5, 32, 16, dtype=torch.bfloat16),
        torch.zeros(5, 16, 16, dtype=torch.bfloat16),
        torch.ones(2, 3),
        torch.zeros(2, 3, dtype=torch.int32),
        "silu",
        global_num_experts=128,
        expert_map=expert_map,
    )
    assert seen_tn == {"start": 48, "end": 53}
    assert torch.equal(out, torch.zeros_like(hidden))


def test_mxfp4_and_fp8_moe_methods_validate_non_divisible_linear_expert_map(
    monkeypatch,
):
    from vllm_iluvatar.model_executor.layers.fused_moe.experts import (
        ilu_compute_backend,
    )
    from vllm_iluvatar.model_executor.layers.fused_moe.experts.ilu_compute_backend import (  # noqa: E501
        MoEComputeSelection,
    )
    from vllm_iluvatar.model_executor.layers.quantization.backends.fp4 import (
        fp8_moe,
        mxfp4_moe,
    )
    from vllm_iluvatar.model_executor.layers.quantization.common import mxfp4_loader

    local_n, linear_map, _ = determine_expert_map(24, 8, 128, "linear")
    _, rr_map, _ = determine_expert_map(24, 8, 128, "round_robin")

    class _StopAfterCheck(Exception):
        pass

    fake_backend = SimpleNamespace(
        requires_contiguous_experts=True,
        support_error=lambda *_: None,
        weight_spec=object(),
        weight_specs={"NN": object()},
        intermediate=256,
        config=SimpleNamespace(w2_k_padded=None, w13_k_padded=None, w2_n_padded=None),
    )

    # 1. IluMxfp4MoEMethod
    monkeypatch.setattr(mxfp4_moe, "get_current_vllm_config_or_none", lambda: None)
    monkeypatch.setattr(
        ilu_compute_backend, "make_moe_compute", lambda *_: fake_backend
    )
    monkeypatch.setattr(
        mxfp4_loader,
        "make_mxfp4_loader",
        MagicMock(side_effect=_StopAfterCheck),
    )
    mxfp4_method = mxfp4_moe.IluMxfp4MoEMethod.__new__(mxfp4_moe.IluMxfp4MoEMethod)
    mxfp4_method._checkpoint_loader = None
    mxfp4_method.selection = MoEComputeSelection("ixmm_w4a8", "NN", "ivcore11")
    mxfp4_method.moe = SimpleNamespace(
        has_bias=False,
        is_act_and_mul=True,
        tp_size=1,
        tp_rank=0,
        ep_size=24,
        ep_rank=8,
        hidden_dim_unpadded=256,
        intermediate_size_per_partition_unpadded=256,
    )
    mxfp4_layer = SimpleNamespace(
        moe_config=SimpleNamespace(
            hidden_dim=256,
            intermediate_size_per_partition=256,
            intermediate_size_per_partition_unpadded=256,
            ep_rank=8,
            ep_size=24,
        ),
        local_num_experts=local_n,
        global_num_experts=128,
        activation="silu",
        apply_router_weight_on_input=False,
        expert_map=linear_map,
    )
    with pytest.raises(_StopAfterCheck):
        mxfp4_method.create_weights(mxfp4_layer, local_n, 256, 256, torch.bfloat16)

    mxfp4_layer.expert_map = rr_map
    with pytest.raises(ValueError, match="contiguous expert placement"):
        mxfp4_method.create_weights(mxfp4_layer, local_n, 256, 256, torch.bfloat16)

    # 2. IluFp8MoEMethod
    monkeypatch.setattr(ilu_compute_backend, "get_moe_backend", lambda *_: fake_backend)
    fp8_method = fp8_moe.IluFp8MoEMethod.__new__(fp8_moe.IluFp8MoEMethod)
    fp8_method._checkpoint_loader = None
    fp8_method.selection = MoEComputeSelection("ixmm_w4a8", "NN", "ivcore11")
    fp8_method.moe = SimpleNamespace(
        has_bias=False,
        is_act_and_mul=True,
        tp_size=1,
        tp_rank=0,
        ep_size=24,
        ep_rank=8,
        hidden_dim_unpadded=256,
        intermediate_size_per_partition_unpadded=256,
    )
    fp8_method._make_loader = MagicMock(side_effect=_StopAfterCheck)
    fp8_layer = SimpleNamespace(
        moe_config=SimpleNamespace(
            hidden_dim=256,
            intermediate_size_per_partition=256,
            intermediate_size_per_partition_unpadded=256,
            ep_rank=8,
            ep_size=24,
        ),
        local_num_experts=local_n,
        global_num_experts=128,
        activation="silu",
        apply_router_weight_on_input=False,
        expert_map=linear_map,
    )
    with pytest.raises(_StopAfterCheck):
        fp8_method.create_weights(fp8_layer, local_n, 256, 256, torch.bfloat16)

    fp8_layer.expert_map = rr_map
    with pytest.raises(ValueError, match="contiguous expert placement"):
        fp8_method.create_weights(fp8_layer, local_n, 256, 256, torch.bfloat16)


@pytest.mark.parametrize("quant_kind", ["awq", "gptq"])
@pytest.mark.parametrize(
    ("num_experts", "ep_size", "ep_rank", "expected"),
    [
        (8, 2, 1, (4, 8)),
        (128, 24, 8, (48, 53)),
    ],
)
def test_awq_and_gptq_forward_modular_uses_moe_config_linear_range(
    monkeypatch, quant_kind, num_experts, ep_size, ep_rank, expected
):
    import ixformer.inference.functions as ixf_ops
    from vllm.config import VllmConfig, set_current_vllm_config
    from vllm.forward_context import override_forward_context
    from vllm.model_executor.layers.fused_moe.config import (
        FusedMoEConfig,
        FusedMoEParallelConfig,
        MoEActivation,
        RoutingMethodType,
    )
    from vllm.model_executor.layers.fused_moe.expert_map_manager import (
        ExpertMapManager,
    )

    from vllm_iluvatar.model_executor.layers.fused_moe.ilu_routed_experts import (
        IluRoutedExperts,
    )
    from vllm_iluvatar.model_executor.layers.quantization.configs.awq import (
        IluAutoAWQConfig,
    )
    from vllm_iluvatar.model_executor.layers.quantization.configs.gptq import (
        IluAutoGPTQConfig,
    )

    quant_cls = IluAutoAWQConfig if quant_kind == "awq" else IluAutoGPTQConfig
    parallel_cfg = FusedMoEParallelConfig(
        tp_size=1,
        pcp_size=1,
        dp_size=1,
        ep_size=ep_size,
        tp_rank=0,
        pcp_rank=0,
        dp_rank=0,
        ep_rank=ep_rank,
        sp_size=1,
        use_ep=True,
        all2all_backend="allgather_reducescatter",
        enable_eplb=False,
    )
    mapping = ExpertMapManager(
        128, 2, num_experts, 0, None, parallel_cfg, "linear", False
    )
    moe_cfg = FusedMoEConfig(
        num_experts,
        2,
        256,
        256,
        mapping.local_num_experts,
        num_experts,
        MoEActivation.SILU,
        "cpu",
        RoutingMethodType.Renormalize,
        parallel_cfg,
        torch.float16,
    )
    quant = quant_cls.from_config(
        {
            "bits": 4,
            "group_size": 128,
            "zero_point": True,
            "sym": True,
            "desc_act": False,
        }
    )

    recorded: dict[str, int] = {}

    def fake_index_ep(**kwargs):
        recorded["start"] = kwargs["start_expert_id"]
        recorded["end"] = kwargs["end_expert_id"]
        counts = torch.zeros(mapping.local_num_experts, dtype=torch.int32)
        return None, None, counts, counts, 0

    monkeypatch.setattr(ixf_ops, "moe_compute_token_index_ep", fake_index_ep)

    with set_current_vllm_config(VllmConfig()):
        layer = IluRoutedExperts(
            "model.layers.0.mlp.experts",
            torch.float16,
            moe_cfg,
            quant,
            mapping,
        )
        layer.quant_method.process_weights_after_loading(layer)
        layer._ensure_moe_quant_config_init()
        with override_forward_context(SimpleNamespace(attn_metadata=None)):
            out = layer.forward_modular(
                torch.zeros(1, 256, dtype=torch.float16),
                torch.ones(1, 2),
                torch.tensor([[0, 1]], dtype=torch.int32),
            )

    assert (recorded["start"], recorded["end"]) == expected
    assert out.shape == (1, 256)
    assert torch.equal(out, torch.zeros_like(out))


@pytest.mark.parametrize("quant_kind", ["awq", "gptq"])
def test_awq_and_gptq_reject_active_round_robin_and_keep_single_group_fallback(
    quant_kind,
):
    from vllm.config import VllmConfig, set_current_vllm_config
    from vllm.model_executor.layers.fused_moe.config import (
        FusedMoEConfig,
        FusedMoEParallelConfig,
        MoEActivation,
        RoutingMethodType,
    )
    from vllm.model_executor.layers.fused_moe.expert_map_manager import (
        ExpertMapManager,
    )

    from vllm_iluvatar.model_executor.layers.fused_moe.ilu_routed_experts import (
        IluRoutedExperts,
    )
    from vllm_iluvatar.model_executor.layers.quantization.configs.awq import (
        IluAutoAWQConfig,
    )
    from vllm_iluvatar.model_executor.layers.quantization.configs.gptq import (
        IluAutoGPTQConfig,
    )

    quant_cls = IluAutoAWQConfig if quant_kind == "awq" else IluAutoGPTQConfig
    parallel_cfg = FusedMoEParallelConfig(
        tp_size=2,
        pcp_size=1,
        dp_size=1,
        ep_size=2,
        tp_rank=1,
        pcp_rank=0,
        dp_rank=0,
        ep_rank=1,
        sp_size=1,
        use_ep=True,
        all2all_backend="allgather_reducescatter",
        enable_eplb=False,
    )
    quant = quant_cls.from_config(
        {
            "bits": 4,
            "group_size": 128,
            "zero_point": True,
            "sym": True,
            "desc_act": False,
        }
    )

    with set_current_vllm_config(VllmConfig()):
        # Multi-group round_robin stays active -> must fail fast before allocation.
        rr_mapping = ExpertMapManager(
            128, 2, 8, 0, 2, parallel_cfg, "round_robin", False
        )
        rr_cfg = FusedMoEConfig(
            8,
            2,
            256,
            256,
            rr_mapping.local_num_experts,
            8,
            MoEActivation.SILU,
            "cpu",
            RoutingMethodType.Renormalize,
            parallel_cfg,
            torch.float16,
        )
        with pytest.raises(ValueError, match="linear expert placement"):
            IluRoutedExperts(
                "model.layers.0.mlp.experts",
                torch.float16,
                rr_cfg,
                quant,
                rr_mapping,
                use_grouped_topk=True,
                num_expert_group=2,
                topk_group=1,
            )

        # Single-group round_robin automatically falls back to linear -> allowed.
        fallback_mapping = ExpertMapManager(
            128, 2, 8, 0, None, parallel_cfg, "round_robin", False
        )
        fallback_cfg = FusedMoEConfig(
            8,
            2,
            256,
            256,
            fallback_mapping.local_num_experts,
            8,
            MoEActivation.SILU,
            "cpu",
            RoutingMethodType.Renormalize,
            parallel_cfg,
            torch.float16,
        )
        layer = IluRoutedExperts(
            "model.layers.0.mlp.experts",
            torch.float16,
            fallback_cfg,
            quant,
            fallback_mapping,
        )
        assert layer.expert_placement_strategy == "linear"


@pytest.mark.parametrize("quant_kind", ["awq", "gptq"])
@pytest.mark.parametrize("with_shared", [False, True])
def test_awq_and_gptq_zero_hit_preserves_shared_experts_input(
    monkeypatch, quant_kind, with_shared
):
    import ixformer.inference.functions as ixf_ops
    from vllm.config import VllmConfig, set_current_vllm_config
    from vllm.forward_context import override_forward_context
    from vllm.model_executor.layers.fused_moe.config import (
        FusedMoEConfig,
        FusedMoEParallelConfig,
        MoEActivation,
        RoutingMethodType,
    )
    from vllm.model_executor.layers.fused_moe.expert_map_manager import (
        ExpertMapManager,
    )

    from vllm_iluvatar.model_executor.layers.fused_moe.ilu_routed_experts import (
        IluRoutedExperts,
    )
    from vllm_iluvatar.model_executor.layers.quantization.configs.awq import (
        IluAutoAWQConfig,
    )
    from vllm_iluvatar.model_executor.layers.quantization.configs.gptq import (
        IluAutoGPTQConfig,
    )

    quant_cls = IluAutoAWQConfig if quant_kind == "awq" else IluAutoGPTQConfig
    parallel_cfg = FusedMoEParallelConfig(
        tp_size=2,
        pcp_size=1,
        dp_size=1,
        ep_size=2,
        tp_rank=1,
        pcp_rank=0,
        dp_rank=0,
        ep_rank=1,
        sp_size=1,
        use_ep=True,
        all2all_backend="allgather_reducescatter",
        enable_eplb=False,
    )
    mapping = ExpertMapManager(128, 2, 8, 0, None, parallel_cfg, "linear", False)
    moe_cfg = FusedMoEConfig(
        8,
        2,
        256,
        256,
        mapping.local_num_experts,
        8,
        MoEActivation.SILU,
        "cpu",
        RoutingMethodType.Renormalize,
        parallel_cfg,
        torch.float16,
    )
    quant = quant_cls.from_config(
        {
            "bits": 4,
            "group_size": 128,
            "zero_point": True,
            "sym": True,
            "desc_act": False,
        }
    )

    def fake_index_ep(**kwargs):
        assert (kwargs["start_expert_id"], kwargs["end_expert_id"]) == (4, 8)
        counts = torch.zeros(mapping.local_num_experts, dtype=torch.int32)
        return None, None, counts, counts, 0

    monkeypatch.setattr(ixf_ops, "moe_compute_token_index_ep", fake_index_ep)

    shared = torch.full((1, 256), 13.0, dtype=torch.float16) if with_shared else None
    with set_current_vllm_config(VllmConfig()):
        layer = IluRoutedExperts(
            "model.layers.0.mlp.experts",
            torch.float16,
            moe_cfg,
            quant,
            mapping,
        )
        layer.quant_method.process_weights_after_loading(layer)
        layer._ensure_moe_quant_config_init()
        with override_forward_context(SimpleNamespace(attn_metadata=None)):
            out = layer.quant_method.apply(
                layer=layer,
                x=torch.zeros(1, 256, dtype=torch.float16),
                topk_weights=torch.ones(1, 2),
                topk_ids=torch.tensor([[0, 1]], dtype=torch.int32),
                shared_experts=None,
                shared_experts_input=shared,
            )

    if with_shared:
        assert torch.equal(out, shared)
        assert out.data_ptr() != shared.data_ptr()
    else:
        assert torch.equal(out, torch.zeros((1, 256), dtype=torch.float16))


@pytest.mark.parametrize("with_shared", [False, True])
def test_w8a8_int8_zero_hit_preserves_shared_experts_input(monkeypatch, with_shared):
    from vllm_iluvatar.model_executor.layers.quantization.compressed_tensors.compressed_tensors_moe import (  # noqa: E501
        ilu_compressed_tensors_moe_w8a8_int8 as w8a8_mod,
    )

    method = object.__new__(w8a8_mod.IluCompressedTensorsW8A8Int8MoEMethod)
    method.gemm_format = "NN"
    method.static_input_scales = False
    method.has_bias = False

    def fake_index_ep(**kwargs):
        assert (kwargs["start_expert_id"], kwargs["end_expert_id"]) == (4, 8)
        counts = torch.zeros(4, dtype=torch.int32)
        return None, None, counts, counts, 0

    monkeypatch.setattr(
        w8a8_mod, "get_forward_context", lambda: SimpleNamespace(attn_metadata=None)
    )
    monkeypatch.setattr(w8a8_mod, "_is_only_decode", lambda _m: False)
    monkeypatch.setattr(w8a8_mod, "_ensure_cuda_graph_safe_dispatch", lambda *a: None)
    monkeypatch.setattr(
        w8a8_mod,
        "ixfops",
        SimpleNamespace(moe_compute_token_index_ep=fake_index_ep),
    )

    layer = SimpleNamespace(
        activation=SimpleNamespace(value="silu"),
        apply_router_weight_on_input=False,
        expert_map=torch.tensor([-1, -1, -1, -1, 0, 1, 2, 3], dtype=torch.int32),
        global_num_experts=8,
        local_num_experts=4,
        moe_config=SimpleNamespace(ep_rank=1, ep_size=2),
    )
    shared = torch.full((2, 64), 13.0, dtype=torch.bfloat16) if with_shared else None
    out = method.apply(
        layer=layer,
        x=torch.zeros((2, 64), dtype=torch.bfloat16),
        topk_weights=torch.ones((2, 2), dtype=torch.float32),
        topk_ids=torch.tensor([[0, 1], [2, 3]], dtype=torch.int32),
        shared_experts=None,
        shared_experts_input=shared,
    )
    if with_shared:
        assert torch.equal(out, shared)
        assert out.data_ptr() != shared.data_ptr()
    else:
        assert torch.equal(out, torch.zeros((2, 64), dtype=torch.bfloat16))


@pytest.mark.parametrize("method_kind", ["mxfp4", "fp8"])
@pytest.mark.parametrize(
    "num_experts,ep_size,ep_rank,tn_allowed",
    [
        (3, 2, 0, False),
        (3, 2, 1, False),
        (8, 6, 0, False),
        (8, 6, 5, False),
        (128, 24, 8, True),
    ],
)
def test_mxfp4_and_fp8_reject_tn_when_any_rank_has_single_expert_and_allow_nn(
    monkeypatch, method_kind, num_experts, ep_size, ep_rank, tn_allowed
):
    from vllm.model_executor.layers.fused_moe.expert_map_manager import (
        determine_expert_map,
    )

    from vllm_iluvatar.model_executor.layers.fused_moe.experts import (
        ilu_compute_backend,
    )
    from vllm_iluvatar.model_executor.layers.fused_moe.experts.ilu_compute_backend import (  # noqa: E501
        MoEComputeSelection,
    )
    from vllm_iluvatar.model_executor.layers.quantization.backends.fp4 import (
        fp8_moe,
        mxfp4_moe,
    )
    from vllm_iluvatar.model_executor.layers.quantization.common import mxfp4_loader

    local_n, expert_map, _ = determine_expert_map(
        ep_size, ep_rank, num_experts, "linear"
    )

    class StubBackend:
        requires_contiguous_experts = True
        weight_spec = object()
        weight_specs = {"TN": object(), "NN": object()}
        intermediate = 256
        config = SimpleNamespace(w2_k_padded=None, w13_k_padded=None, w2_n_padded=None)

        @staticmethod
        def support_error(_compute, _selection):
            return None

    class StubLoader:
        def create_weights(self, layer, attrs):
            layer.register_parameter(
                "w13_weight", torch.nn.Parameter(torch.empty(1), requires_grad=False)
            )

    monkeypatch.setattr(
        ilu_compute_backend, "make_moe_compute", lambda *a: StubBackend()
    )
    monkeypatch.setattr(
        ilu_compute_backend, "get_moe_backend", lambda *a: StubBackend()
    )
    monkeypatch.setattr(mxfp4_loader, "make_mxfp4_loader", lambda *a: StubLoader())

    for layout in ("TN", "NN"):
        selection = MoEComputeSelection("ixinfer_w4a8", layout, "ivcore11")
        moe_cfg = SimpleNamespace(
            has_bias=False,
            is_act_and_mul=True,
            hidden_dim=256,
            hidden_dim_unpadded=256,
            intermediate_size_per_partition=256,
            intermediate_size_per_partition_unpadded=256,
            ep_rank=ep_rank,
            ep_size=ep_size,
            tp_size=1,
            tp_rank=0,
        )
        layer = torch.nn.Module()
        layer.moe_config = moe_cfg
        layer.expert_map = expert_map
        layer.local_num_experts = local_n
        layer.global_num_experts = num_experts
        layer.activation = SimpleNamespace(value="silu")
        layer.apply_router_weight_on_input = False

        if method_kind == "mxfp4":
            method = object.__new__(mxfp4_moe.IluMxfp4MoEMethod)
            method.moe = moe_cfg
            method.selection = selection
            method._checkpoint_loader = None
            monkeypatch.setattr(
                mxfp4_moe, "get_current_vllm_config_or_none", lambda: None
            )
        else:
            method = object.__new__(fp8_moe.IluFp8MoEMethod)
            method.moe = moe_cfg
            method.selection = selection
            method._checkpoint_loader = None
            method._make_loader = lambda *a: StubLoader()

        if layout == "TN" and not tn_allowed:
            with pytest.raises(ValueError, match="at least 2 experts per EP rank"):
                method.create_weights(layer, local_n, 256, 256, torch.bfloat16)
            assert not list(layer.parameters())
        else:
            method.create_weights(layer, local_n, 256, 256, torch.bfloat16)
            assert list(layer.parameters())


@pytest.mark.parametrize(
    "num_experts,ep_size,ep_rank,hit_expert_id",
    [
        (3, 2, 0, 0),
        (3, 2, 1, 2),
        (8, 6, 0, 0),
        (8, 6, 5, 7),
    ],
)
def test_compressed_tensors_w4a8_tn_single_expert_auto_repacks_to_nn_and_rejects_explicit_tn(
    monkeypatch, num_experts, ep_size, ep_rank, hit_expert_id
):
    from compressed_tensors.quantization import QuantizationStrategy
    from vllm.model_executor.layers.fused_moe.expert_map_manager import (
        determine_expert_map,
    )

    from vllm_iluvatar.model_executor.layers.quantization.compressed_tensors.compressed_tensors_moe import (  # noqa: E501
        ilu_compressed_tensors_moe_w4a8_int8 as w4a8_mod,
    )

    local_n, expert_map, _ = determine_expert_map(
        ep_size, ep_rank, num_experts, "linear"
    )
    moe_cfg = SimpleNamespace(
        has_bias=False,
        num_experts=num_experts,
        ep_size=ep_size,
        ep_rank=ep_rank,
    )
    weight_quant = SimpleNamespace(
        group_size=None,
        strategy=QuantizationStrategy.CHANNEL,
        symmetric=True,
    )
    input_quant = SimpleNamespace(
        strategy=QuantizationStrategy.TOKEN,
        dynamic=True,
    )

    # 1. Explicit VLLM_ILU_MOE_RUNTIME_LAYOUT=TN must fail fast on ALL EP ranks.
    monkeypatch.setenv("VLLM_ILU_MOE_EP_LL_MOE_ALGO", "GEMV")
    monkeypatch.setenv("VLLM_ILU_MOE_RUNTIME_LAYOUT", "TN")
    explicit_method = w4a8_mod.IluCompressedTensorsW4A8Int8MoEMethod(
        weight_quant=weight_quant,
        input_quant=input_quant,
        moe=moe_cfg,
        ilu_params={"gemm_format": "TN", "pack_version": 2},
    )
    explicit_layer = torch.nn.Module()
    explicit_layer.moe_config = moe_cfg
    explicit_layer.global_num_experts = num_experts
    explicit_layer.local_num_experts = local_n
    explicit_layer.expert_map = expert_map
    with pytest.raises(ValueError, match="at least 2 experts per EP rank"):
        explicit_method.create_weights(
            explicit_layer, local_n, 256, 256, torch.bfloat16
        )
    assert not list(explicit_layer.parameters())

    # 2. Default TN v2 checkpoint auto-switches to NN on ALL ranks so single-expert
    #    hits execute with format=0 (NN) instead of violating moe.cpp's TN limit.
    monkeypatch.delenv("VLLM_ILU_MOE_RUNTIME_LAYOUT", raising=False)
    auto_method = w4a8_mod.IluCompressedTensorsW4A8Int8MoEMethod(
        weight_quant=weight_quant,
        input_quant=input_quant,
        moe=moe_cfg,
        ilu_params={"gemm_format": "TN", "pack_version": 2},
    )
    layer = torch.nn.Module()
    layer.moe_config = moe_cfg
    layer.global_num_experts = num_experts
    layer.local_num_experts = local_n
    layer.expert_map = expert_map
    layer.top_k = 1
    layer.activation = SimpleNamespace(value="silu")
    layer.apply_router_weight_on_input = False
    auto_method.create_weights(layer, local_n, 256, 256, torch.bfloat16)
    assert auto_method.runtime_gemm_format == "NN"
    layer.w13_weight.zero_()
    layer.w2_weight.zero_()
    layer.w13_weight_scale.fill_(1.0)
    layer.w2_weight_scale.fill_(1.0)
    auto_method.process_weights_after_loading(layer)
    assert auto_method.gemm_format == "NN"
    assert auto_method.gemm1_info.format == auto_method.gemm2_info.format == 0

    recorded_formats: list[int] = []

    def fake_index_ep(**kwargs):
        start, end = kwargs["start_expert_id"], kwargs["end_expert_id"]
        assert start <= hit_expert_id < end
        counts = torch.zeros(local_n, dtype=torch.int32)
        counts[hit_expert_id - start] = 1
        return (
            torch.tensor([0], dtype=torch.int32),
            torch.tensor([0], dtype=torch.int32),
            counts,
            counts,
            1,
        )

    def fake_gemm(**kwargs):
        recorded_formats.append(kwargs["format"])
        n_out = kwargs["w_scales"].shape[-1]
        out = kwargs.get("output")
        if out is None:
            return torch.zeros((kwargs["input"].shape[0], n_out), dtype=torch.bfloat16)
        out.zero_()
        return out

    monkeypatch.setattr(
        w4a8_mod,
        "ixfops",
        SimpleNamespace(
            moe_compute_token_index_ep=fake_index_ep,
            moe_w4a8_group_gemm=fake_gemm,
            moe_output_reduce_sum=lambda **kw: torch.zeros(
                (1, 256), dtype=torch.bfloat16
            ),
        ),
    )
    auto_method._expand_and_quant = lambda **kw: (
        torch.zeros((1, 256), dtype=torch.int8),
        torch.ones((1,), dtype=torch.float32),
    )
    auto_method._activation_and_quant = lambda **kw: (
        torch.zeros((1, 256), dtype=torch.int8),
        torch.ones((1,), dtype=torch.float32),
    )
    out = auto_method._apply_ep(
        layer=layer,
        x=torch.zeros((1, 256), dtype=torch.bfloat16),
        topk_weights=torch.ones((1, 1), dtype=torch.float32),
        topk_ids=torch.tensor([[hit_expert_id]], dtype=torch.int32),
        shared_experts_input=None,
        run_decode=False,
    )
    assert out.shape == (1, 256)
    assert recorded_formats == [0, 0]
