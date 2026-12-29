# SPDX-License-Identifier: Apache-2.0
from types import SimpleNamespace

import pytest
import torch
from vllm import envs
from vllm.forward_context import override_forward_context
from vllm.model_executor.layers.fused_moe.router.router_factory import (
    create_fused_moe_router,
)
from vllm.model_executor.layers.fused_moe.router.routing_simulator_router import (
    RoutingSimulator,
)

from vllm_iluvatar import envs as ilu_envs
from vllm_iluvatar.ilu_patch import general_patch
from vllm_iluvatar.ilu_patch.general_patches.moe.patch_moe_routing_simulator import (
    register,
)
from vllm_iluvatar.model_executor.layers.fused_moe.router.fixed_experts import (
    FixedExpertRouting,
)


@pytest.mark.parametrize("indices_type", [None, torch.int32, torch.int64])
def test_fixed_routing_ignores_logits_and_returns_independent_contiguous_results(
    indices_type,
):
    router = FixedExpertRouting((0, 3))
    expected_dtype = indices_type if indices_type is not None else torch.int32
    for rows in (1, 4, 0, 1):
        x = torch.zeros(rows, 4)
        logits = torch.randn(rows, 6)
        weights, ids = router.route_tokens(x, logits, 2, indices_type)
        torch.testing.assert_close(weights, torch.full((rows, 2), 0.5))
        torch.testing.assert_close(
            ids, torch.tensor([0, 3], dtype=expected_dtype).expand(rows, 2)
        )
        assert weights.is_contiguous() and ids.is_contiguous()
        weights.zero_()
        ids.zero_()


@pytest.mark.parametrize("skip_padding", [True, False])
def test_fixed_routing_respects_padding(monkeypatch, skip_padding):
    monkeypatch.setitem(vars(envs), "VLLM_MOE_SKIP_PADDING", skip_padding)
    router = FixedExpertRouting((0, 3))
    x = torch.zeros(2, 4)
    ctx = SimpleNamespace(is_padding=torch.tensor([False, True, True]))
    with override_forward_context(ctx):
        weights, ids = router.route_tokens(x, x, 2)
        expected_weight = 0.0 if skip_padding else 0.5
        assert weights.tolist() == [[0.5, 0.5], [expected_weight] * 2]
        assert ids.tolist() == [[0, 3], [-1, -1] if skip_padding else [0, 3]]

        ctx.is_padding.zero_()
        weights, ids = router.route_tokens(x, x, 2)
        assert weights.tolist() == [[0.5, 0.5]] * 2
        assert ids.tolist() == [[0, 3]] * 2


@pytest.mark.parametrize("expert_ids", [(), (-1, 3), (3, 3)])
def test_invalid_fixed_ids(expert_ids):
    with pytest.raises(ValueError, match="non-negative and unique"):
        FixedExpertRouting(expert_ids)


def test_fixed_ids_match_model():
    router = FixedExpertRouting((0, 3))
    x = torch.zeros(1, 4)
    with pytest.raises(ValueError, match="model's top-k"):
        router.route_tokens(x, torch.zeros(1, 4), 1)
    with pytest.raises(ValueError, match="less than 3"):
        router.route_tokens(x, torch.zeros(1, 3), 2)


@pytest.fixture
def strategies(monkeypatch):
    monkeypatch.setattr(general_patch, "_APPLIED", set())
    strategies = RoutingSimulator._routing_strategies.copy()
    strategies.pop("fixed_experts", None)
    monkeypatch.setattr(RoutingSimulator, "_routing_strategies", strategies)
    return strategies


@pytest.mark.parametrize("strategy", [None, "uniform_random", "normal_routing"])
def test_fixed_routing_is_opt_in(monkeypatch, strategies, strategy):
    builtin_strategies = strategies.copy()
    if strategy is None:
        monkeypatch.delenv("VLLM_MOE_ROUTING_SIMULATION_STRATEGY", raising=False)
    else:
        monkeypatch.setenv("VLLM_MOE_ROUTING_SIMULATION_STRATEGY", strategy)
    monkeypatch.setenv("VLLM_ILU_FIXED_EXPERT_IDS", "invalid")
    register()
    assert strategies == builtin_strategies
    assert ilu_envs.is_scoped_env("VLLM_ILU_FIXED_EXPERT_IDS")


@pytest.mark.parametrize("strategy", ["fixed_experts", "FIXED_EXPERTS"])
def test_fixed_routing_registration_is_idempotent(monkeypatch, strategies, strategy):
    builtin_strategies = strategies.copy()
    monkeypatch.setenv("VLLM_MOE_ROUTING_SIMULATION_STRATEGY", strategy)
    monkeypatch.setenv("VLLM_ILU_FIXED_EXPERT_IDS", "0,3")
    register()
    router = strategies["fixed_experts"]
    assert router.expert_ids == (0, 3)
    register()
    assert strategies["fixed_experts"] is router
    for name in ("uniform_random", "normal_routing"):
        assert strategies[name] is builtin_strategies[name]


def test_fixed_routing_uses_vllm_strategy(monkeypatch, strategies):
    # The factory and simulator use the resolved vLLM value, not a fresh OS read.
    monkeypatch.delenv("VLLM_MOE_ROUTING_SIMULATION_STRATEGY", raising=False)
    monkeypatch.setitem(
        vars(envs), "VLLM_MOE_ROUTING_SIMULATION_STRATEGY", "fixed_experts"
    )
    monkeypatch.setenv("VLLM_ILU_FIXED_EXPERT_IDS", "0,1,2,3,4,5,6,7")
    register()
    router = create_fused_moe_router(top_k=8, global_num_experts=128)
    x = torch.zeros(2, 4)
    weights, ids = router.select_experts(x, torch.randn(2, 128))
    assert ids.tolist() == [list(range(8))] * 2
    torch.testing.assert_close(weights, torch.full((2, 8), 1 / 8))
    draft = create_fused_moe_router(top_k=3, global_num_experts=128)
    with pytest.raises(ValueError, match="needs 3 expert IDs"):
        draft.select_experts(x, torch.randn(2, 128))


@pytest.mark.parametrize("value", [None, "", "a,b", "0,3,"])
def test_fixed_routing_rejects_invalid_env(monkeypatch, strategies, value):
    monkeypatch.setenv("VLLM_MOE_ROUTING_SIMULATION_STRATEGY", "fixed_experts")
    if value is None:
        monkeypatch.delenv("VLLM_ILU_FIXED_EXPERT_IDS", raising=False)
    else:
        monkeypatch.setenv("VLLM_ILU_FIXED_EXPERT_IDS", value)
    with pytest.raises(ValueError, match="VLLM_ILU_FIXED_EXPERT_IDS"):
        register()
    assert "fixed_experts" not in strategies
