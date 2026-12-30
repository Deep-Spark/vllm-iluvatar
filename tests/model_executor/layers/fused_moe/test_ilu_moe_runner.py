# SPDX-License-Identifier: Apache-2.0
"""Tests for IluMoERunner.

CPU-only tests verify scheduling, phase selection and real context boundaries.
Native two-rank DP/PCP collectives and CUDA Graph replay are covered in
``tests/distributed/test_moe_runner_ag.py``. These are not full-model accuracy
or DeepEP HT/LL kernel validation.
"""

from __future__ import annotations

from contextlib import nullcontext
from unittest.mock import MagicMock, PropertyMock, patch

import pytest
import torch
from vllm.model_executor.layers.fused_moe.runner.moe_runner import (
    MoERunner,
    _moe_forward_shared,
)
from vllm.model_executor.layers.fused_moe.runner.shared_experts import (
    SharedExpertsOrder,
)
from vllm.model_executor.layers.fused_moe.unquantized_fused_moe_method import (
    UnquantizedFusedMoEMethod as CommunityUnquantizedFusedMoEMethod,
)

from tests.conftest import requires_corex30
from vllm_iluvatar.model_executor.layers.fused_moe.runner.ilu_moe_runner import (
    IluMoERunner,
)

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _make_stub_runner(
    *,
    routed_scaling_factor: float = 2.0,
    in_dtype: torch.dtype = torch.bfloat16,
    has_shared_experts: bool = True,
    enable_elastic_ep: bool = False,
) -> IluMoERunner:
    """Create an IluMoERunner with __init__ bypassed (mock internals).

    We must bootstrap nn.Module internals so that __getattr__ / __setattr__
    don't crash, AND we need routed_experts.quant_method to satisfy the
    _quant_method property (which is a data descriptor that __dict__ cannot
    shadow).
    """
    obj = IluMoERunner.__new__(IluMoERunner)

    # Bootstrap nn.Module internals (normally done by nn.Module.__init__)
    obj.__dict__["_parameters"] = {}
    obj.__dict__["_buffers"] = {}
    obj.__dict__["_modules"] = {}
    obj.__dict__["_non_persistent_buffers_set"] = set()
    obj.__dict__["training"] = False

    moe_config = MagicMock()
    moe_config.in_dtype = in_dtype
    moe_config.dp_size = 1
    moe_config.pcp_size = 1
    moe_config.hidden_dim_unpadded = 128

    obj.moe_config = moe_config
    obj.__dict__["_ilu_fused_ep_combine_eligible_cached"] = False
    obj.routed_scaling_factor = routed_scaling_factor
    obj.shared_experts_scaling_factor = 1.0
    obj._ag_shared_overlap_enabled = False
    obj._shared_routed_overlap_enabled = False
    shared = MagicMock() if has_shared_experts else None
    obj._shared_experts = shared

    # _quant_method is a read-only property returning
    # self.routed_experts.quant_method, so we mock routed_experts.
    routed = MagicMock()
    routed.quant_method = MagicMock()
    routed.quant_method.has_unpadded_output = False
    obj.routed_experts = routed

    return obj


class UnquantizedFusedMoEMethod(CommunityUnquantizedFusedMoEMethod):
    def __init__(self):
        pass


# ---------------------------------------------------------------------------
# CPU-only tests
# ---------------------------------------------------------------------------


class TestInheritance:
    def test_is_subclass(self):
        mro_names = [cls.__name__ for cls in IluMoERunner.__mro__]
        assert "MoERunner" in mro_names

    def test_is_distinct(self):
        assert IluMoERunner.__name__ == "IluMoERunner"
        mro_names = [cls.__name__ for cls in IluMoERunner.__mro__]
        assert mro_names.index("IluMoERunner") < mro_names.index("MoERunner")


class TestSelectForward:
    """IluMoERunner._select_forward must bypass torch.compile custom ops
    and always return the Python wrapper."""

    def test_returns_python_wrapper(self):
        runner = _make_stub_runner()
        result = runner._select_forward()
        assert result is _moe_forward_shared


class TestFP16ScalingFactor:
    """When dtype is FP16 and shared_experts is present, __init__ must
    redistribute the scaling factor to avoid FP16 overflow."""

    def test_init_sets_runner_aligned_routed_experts_scale(self):
        routed = MagicMock()
        moe_config = MagicMock()
        moe_config.in_dtype = torch.bfloat16

        def fake_super_init(self, *args, routed_scaling_factor, **kwargs):
            self.routed_scaling_factor = routed_scaling_factor
            self.routed_experts = routed
            self.routed_experts.routed_scaling_factor = 9.0
            self._shared_experts = MagicMock()
            self.moe_config = moe_config

        vllm_config = MagicMock()
        vllm_config.parallel_config.enable_elastic_ep = False
        with (
            patch.object(MoERunner, "__init__", fake_super_init),
            patch(
                "vllm_iluvatar.model_executor.layers.fused_moe.runner"
                ".ilu_moe_runner.get_current_vllm_config",
                return_value=vllm_config,
            ),
        ):
            runner = IluMoERunner(routed_scaling_factor=4.0)

        assert runner.routed_scaling_factor == 4.0
        assert runner.shared_experts_scaling_factor == 1.0
        assert routed.routed_scaling_factor == 9.0
        assert routed._ilu_output_scale == 4.0

    def test_init_fp16_shared_resets_routed_experts_scale(self):
        routed = MagicMock()
        moe_config = MagicMock()
        moe_config.in_dtype = torch.float16

        def fake_super_init(self, *args, routed_scaling_factor, **kwargs):
            self.routed_scaling_factor = routed_scaling_factor
            self.routed_experts = routed
            self.routed_experts.routed_scaling_factor = 9.0
            self._shared_experts = MagicMock()
            self.moe_config = moe_config

        vllm_config = MagicMock()
        vllm_config.parallel_config.enable_elastic_ep = False
        with (
            patch.object(MoERunner, "__init__", fake_super_init),
            patch(
                "vllm_iluvatar.model_executor.layers.fused_moe.runner"
                ".ilu_moe_runner.get_current_vllm_config",
                return_value=vllm_config,
            ),
        ):
            runner = IluMoERunner(routed_scaling_factor=4.0)

        assert runner.routed_scaling_factor == 1.0
        assert runner.shared_experts_scaling_factor == pytest.approx(0.25)
        assert routed.routed_scaling_factor == 9.0
        assert routed._ilu_output_scale == 1.0

    def test_fp16_with_shared_experts(self):
        runner = _make_stub_runner(
            routed_scaling_factor=4.0,
            in_dtype=torch.float16,
            has_shared_experts=True,
        )
        # Simulate __init__ FP16 redistribution logic
        runner.shared_experts_scaling_factor = 1.0
        if (
            runner._shared_experts is not None
            and runner.moe_config.in_dtype == torch.float16
        ):
            runner.routed_scaling_factor = 1.0
            runner.shared_experts_scaling_factor = 1.0 / 4.0

        assert runner.routed_scaling_factor == 1.0
        assert runner.shared_experts_scaling_factor == pytest.approx(0.25)

    def test_bf16_scaling_unchanged(self):
        runner = _make_stub_runner(
            routed_scaling_factor=4.0,
            in_dtype=torch.bfloat16,
            has_shared_experts=True,
        )
        # BF16: no redistribution
        assert runner.routed_scaling_factor == 4.0
        assert runner.shared_experts_scaling_factor == 1.0

    def test_fp16_no_shared_experts(self):
        runner = _make_stub_runner(
            routed_scaling_factor=4.0,
            in_dtype=torch.float16,
            has_shared_experts=False,
        )
        # No shared experts: no redistribution
        assert runner.routed_scaling_factor == 4.0
        assert runner.shared_experts_scaling_factor == 1.0


class TestMaybeApplyRoutedScaleToOutput:
    """_maybe_apply_routed_scale_to_output must multiply shared_output
    by shared_experts_scaling_factor only when dtype is FP16."""

    def test_fp16_scales_shared_output(self):
        runner = _make_stub_runner(in_dtype=torch.float16)
        runner.shared_experts_scaling_factor = 0.25

        shared = torch.ones(4, dtype=torch.float16)
        fused = torch.ones(4, dtype=torch.float16)

        out_shared, out_fused = runner._maybe_apply_routed_scale_to_output(
            shared, fused
        )
        torch.testing.assert_close(
            out_shared,
            torch.full((4,), 0.25, dtype=torch.float16),
        )
        torch.testing.assert_close(out_fused, fused)

    def test_bf16_no_scaling(self):
        runner = _make_stub_runner(in_dtype=torch.bfloat16)
        runner.shared_experts_scaling_factor = 0.25

        shared = torch.ones(4, dtype=torch.bfloat16)
        fused = torch.ones(4, dtype=torch.bfloat16)

        out_shared, out_fused = runner._maybe_apply_routed_scale_to_output(
            shared, fused
        )
        torch.testing.assert_close(out_shared, shared)

    def test_unquantized_bf16_scales_fused_output_with_runner_scale(self):
        runner = _make_stub_runner(in_dtype=torch.bfloat16)
        runner.routed_experts.quant_method = UnquantizedFusedMoEMethod()
        runner.routed_experts._ilu_output_scale = 3.0
        runner.shared_experts_scaling_factor = 0.5
        shared = torch.ones(4, dtype=torch.bfloat16)
        fused = torch.ones(4, dtype=torch.bfloat16)

        out_shared, out_fused = runner._maybe_apply_routed_scale_to_output(
            shared, fused
        )

        torch.testing.assert_close(out_shared, shared)
        torch.testing.assert_close(
            out_fused,
            torch.full((4,), 3.0, dtype=torch.bfloat16),
        )

    def test_fp16_shared_output_uses_init_reset_unquantized_scale(self):
        runner = _make_stub_runner(in_dtype=torch.float16)
        runner.routed_experts.quant_method = UnquantizedFusedMoEMethod()
        runner.routed_experts._ilu_output_scale = 1.0
        runner.shared_experts_scaling_factor = 0.5
        shared = torch.ones(4, dtype=torch.float16)
        fused = torch.ones(4, dtype=torch.float16)

        out_shared, out_fused = runner._maybe_apply_routed_scale_to_output(
            shared, fused
        )

        torch.testing.assert_close(
            out_shared,
            torch.full((4,), 0.5, dtype=torch.float16),
        )
        torch.testing.assert_close(out_fused, fused)

    def test_none_shared_output(self):
        runner = _make_stub_runner(in_dtype=torch.float16)

        fused = torch.ones(4, dtype=torch.float16)
        out_shared, out_fused = runner._maybe_apply_routed_scale_to_output(None, fused)
        assert out_shared is None
        torch.testing.assert_close(out_fused, fused)


class TestApplyQuantMethod:
    def test_mk_internal_overlap_runs_and_returns_shared_experts(self):
        runner = _make_stub_runner()
        shared_output = torch.full((2, 3), 2.0)
        fused_output = torch.full((2, 3), 3.0)
        shared_input = torch.full((2, 3), 1.0)
        topk_weights = torch.full((2, 1), 0.5)
        topk_ids = torch.zeros((2, 1), dtype=torch.int32)

        runner._shared_experts._determine_shared_experts_order.return_value = (
            SharedExpertsOrder.MK_INTERNAL_OVERLAPPED
        )
        runner._shared_experts.output = shared_output
        runner._maybe_apply_shared_experts = MagicMock()
        runner.router = MagicMock()
        runner.router.select_experts.return_value = (topk_weights, topk_ids)
        runner.routed_experts.quant_method.is_monolithic = False
        runner.routed_experts.forward_modular.return_value = fused_output

        returned_shared, returned_fused = runner._apply_quant_method(
            hidden_states=shared_input,
            router_logits=torch.zeros((2, 4)),
            shared_experts_input=shared_input,
        )

        call_kwargs = runner.routed_experts.forward_modular.call_args.kwargs
        assert call_kwargs["shared_experts"] is runner._shared_experts
        assert call_kwargs["shared_experts_input"] is shared_input
        assert returned_shared is shared_output
        assert returned_fused is fused_output


class TestDoNaiveDispatchCombine:
    """do_naive_dispatch_combine must only check dp_size > 1,
    without the community supports_internal_mk guard."""

    def test_dp_size_1(self):
        runner = _make_stub_runner()
        runner.moe_config.dp_size = 1  # MagicMock allows this
        assert runner.do_naive_dispatch_combine is False

    def test_dp_size_gt_1(self):
        runner = _make_stub_runner()
        runner.moe_config.dp_size = 4  # MagicMock allows this
        assert runner.do_naive_dispatch_combine is True


class TestKernelHandlesOwnDispatch:
    """_kernel_handles_own_dispatch delegates to ilu_kernel_handles_own_dispatch."""

    def test_non_modular_returns_false(self):
        runner = _make_stub_runner()
        runner.routed_experts.quant_method = MagicMock(spec=[])

        with patch(
            "vllm_iluvatar.model_executor.layers.fused_moe.runner.ilu_elastic_ep"
            ".ilu_kernel_handles_own_dispatch",
            return_value=False,
        ):
            assert runner._kernel_handles_own_dispatch is False

    def test_modular_non_monolithic_returns_true(self):
        runner = _make_stub_runner()
        with patch(
            "vllm_iluvatar.model_executor.layers.fused_moe.runner.ilu_elastic_ep"
            ".ilu_kernel_handles_own_dispatch",
            return_value=True,
        ):
            assert runner._kernel_handles_own_dispatch is True


class TestForward:
    @requires_corex30
    @pytest.mark.parametrize("defer,tp", [(False, 1), (True, 1), (True, 2)])
    def test_prequantized_expert_sum(self, defer, tp):
        pytest.importorskip("dsv41_kernels.ivcore30")
        from vllm_iluvatar.models.deepseek_v41.perf.ivcore30.moe import CQMoERunner

        runner = _make_stub_runner()
        runner.__class__ = CQMoERunner
        runner.router = MagicMock()
        runner.moe_config.tp_size = tp
        runner.moe_config.is_sequence_parallel = False
        runner.routed_input_transform = None
        runner.routed_output_transform = None
        shared = torch.full((2, 3), 3.0, dtype=torch.bfloat16)
        routed = torch.full_like(shared, 7.0)
        runner._maybe_pad_hidden_states = MagicMock(return_value=(shared, None, None))
        runner._encode_layer_name = MagicMock(return_value="test")
        runner._forward_entry = MagicMock(return_value=(shared, routed))
        runner._maybe_reduce_shared_expert_output = lambda x: x
        runner._maybe_apply_routed_scale_to_output = lambda s, r: (s, r)
        runner._maybe_reduce_final_output = MagicMock(side_effect=lambda x, _: x)
        runner._maybe_add_zero_expert_output = lambda x: x
        module = "vllm_iluvatar.models.deepseek_v41.perf.ivcore30.moe"
        with patch(module + ".get_tp_group", return_value=MagicMock(world_size=tp)):
            result = runner.forward(
                (shared.to(torch.int8), torch.ones(2, 1), shared),
                shared,
                return_uncombined_outputs=defer,
            )
        if defer and tp == 1:
            assert result[0] is shared and result[1] is routed
            runner._maybe_reduce_final_output.assert_not_called()
        else:
            torch.testing.assert_close(result, shared + routed)
            runner._maybe_reduce_final_output.assert_called_once()

    def test_non_tuple_hidden_states_delegate_to_community_forward(self):
        runner = _make_stub_runner()
        hidden_states = torch.ones((2, 3))
        router_logits = torch.ones((2, 4))
        input_ids = torch.arange(2)
        expected = torch.full((2, 3), 5.0)

        with patch.object(MoERunner, "forward", return_value=expected) as forward:
            result = runner.forward(hidden_states, router_logits, input_ids)

        assert result is expected
        forward.assert_called_once_with(hidden_states, router_logits, input_ids)


class TestForwardImpl:
    def test_fused_gate_uses_combined_gate_weight(self):
        runner = _make_stub_runner(has_shared_experts=False)
        runner.gate = MagicMock(return_value=(torch.full((2, 3), -1.0), None))
        runner._fse_fuse_gate = True
        runner._combined_gate_weight = torch.tensor(
            [
                [1.0, 0.0, 0.0],
                [0.0, 2.0, 0.0],
            ]
        )
        runner._maybe_fuse_gate_weights = MagicMock()
        runner._sequence_parallel_context = nullcontext

        hidden_states = torch.tensor(
            [
                [1.0, 2.0, 3.0],
                [4.0, 5.0, 6.0],
            ]
        )
        original_router_logits = torch.zeros(2, 2)
        expected_router_logits = torch.tensor(
            [
                [1.0, 4.0],
                [4.0, 10.0],
            ]
        )

        runner._maybe_dispatch = MagicMock(
            side_effect=lambda hidden, logits, input_ids: (
                hidden,
                logits,
                input_ids,
            )
        )
        runner._apply_quant_method = MagicMock(
            return_value=(None, torch.full((2, 3), 7.0))
        )
        runner._maybe_combine = MagicMock(return_value=torch.full((2, 3), 7.0))

        result = runner._forward_impl(
            hidden_states=hidden_states,
            router_logits=original_router_logits,
            shared_experts_input=None,
            input_ids=None,
        )

        runner._maybe_fuse_gate_weights.assert_called_once_with()
        runner.gate.assert_not_called()
        torch.testing.assert_close(
            runner._apply_quant_method.call_args.kwargs["router_logits"],
            expected_router_logits,
        )
        torch.testing.assert_close(result, torch.full((2, 3), 7.0))


def test_pcp_shared_output_stays_local_until_routed_reduce_scatter():
    runner = _make_stub_runner()
    runner.moe_config.pcp_size = 2
    runner.moe_config.is_sequence_parallel = False
    runner._shared_experts._determine_shared_experts_order.return_value = (
        SharedExpertsOrder.NO_OVERLAP
    )
    runner.routed_experts.quant_method.is_monolithic = False
    runner.router = MagicMock()
    runner.router.select_experts.return_value = (torch.ones(6, 1), torch.zeros(6, 1))
    shared = torch.randn(3, 128)
    routed = torch.randn(6, 128)
    runner._shared_experts.output = shared
    runner.routed_experts.forward_modular.return_value = routed
    runner._maybe_apply_shared_experts = MagicMock()
    out_shared, out_routed = runner._apply_quant_method(
        routed, torch.zeros(6, 1), torch.zeros(3, 128)
    )
    assert out_shared is shared
    assert out_routed is routed
    assert (
        runner.routed_experts.forward_modular.call_args.kwargs["shared_experts_input"]
        is None
    )


@pytest.mark.parametrize("all2all", [False, True])
@pytest.mark.parametrize("kernel_dispatch", [False, True])
def test_pcp_moe_collectives_are_owned_by_one_dispatch_path(all2all, kernel_dispatch):
    runner = _make_stub_runner(has_shared_experts=False)
    runner.moe_config.pcp_size = 2
    runner.moe_config.is_sequence_parallel = False
    runner.moe_config.moe_parallel_config.use_all2all_kernels = all2all
    group = MagicMock()
    group.all_gather.side_effect = lambda x, dim: torch.cat((x, x), dim=dim)
    group.reduce_scatter.side_effect = lambda x, dim: x.chunk(2, dim=dim)[0] * 2
    x, logits, ids = torch.ones(3, 4), torch.ones(3, 2), torch.arange(3)
    runner_dispatch = not all2all or not kernel_dispatch
    with (
        patch(
            "vllm_iluvatar.model_executor.layers.fused_moe.runner.ilu_moe_runner.get_pcp_group",
            return_value=group,
        ),
        patch.object(
            IluMoERunner,
            "_kernel_handles_own_dispatch",
            new_callable=PropertyMock,
            return_value=kernel_dispatch,
        ),
    ):
        routed, scores, tokens = runner._maybe_dispatch(x, logits, ids)
        output = runner._maybe_combine(None, routed)
    assert group.all_gather.call_count == (3 if runner_dispatch else 0)
    assert group.reduce_scatter.call_count == (1 if runner_dispatch else 0)
    assert scores.shape[0] == tokens.shape[0] == (6 if runner_dispatch else 3)
    torch.testing.assert_close(output, x * 2 if runner_dispatch else x)


@pytest.mark.parametrize("deferred_gate", [False, True])
@pytest.mark.parametrize("quantized", [False, True])
def test_pcp_dispatch_keeps_scales_and_token_ids_aligned(quantized, deferred_gate):
    runner = _make_stub_runner(has_shared_experts=False)
    runner.moe_config.pcp_size = 2
    runner.moe_config.moe_parallel_config.use_all2all_kernels = False
    x = torch.arange(12).reshape(3, 4).to(torch.int8 if quantized else torch.bfloat16)
    scale = torch.tensor([[0.1], [0.2], [0.3]])
    ids = torch.tensor([17, 42, 83])
    logits = None if deferred_gate else torch.arange(6).reshape(3, 2).float()
    group = MagicMock()
    # Distinct remote values expose permutations and missing gathers.
    group.all_gather.side_effect = lambda tensor, dim: torch.cat(
        (tensor, tensor + 1), dim=dim
    )
    with patch(
        "vllm_iluvatar.model_executor.layers.fused_moe.runner.ilu_moe_runner.get_pcp_group",
        return_value=group,
    ):
        routed, scores, tokens = runner._maybe_dispatch(
            (x, scale, torch.bfloat16) if quantized else x, logits, ids
        )
    torch.testing.assert_close(tokens, torch.cat((ids, ids + 1)))
    if quantized:
        values, scales, dtype = routed
        assert dtype == torch.bfloat16
        torch.testing.assert_close(scales, torch.cat((scale, scale + 1)))
    else:
        values = routed
    torch.testing.assert_close(values, torch.cat((x, x + 1)))
    if deferred_gate:
        assert scores is None
    else:
        torch.testing.assert_close(scores, torch.cat((logits, logits + 1)))
    assert group.all_gather.call_count == 2 + quantized + (not deferred_gate)


@pytest.mark.parametrize("pcp_size", [1, 2])
def test_precomputed_shared_stays_separate_until_combine(pcp_size):
    runner = _make_stub_runner()
    runner.moe_config.pcp_size = pcp_size
    runner.moe_config.moe_parallel_config.use_all2all_kernels = False
    runner.routed_experts.quant_method.is_monolithic = False
    runner.routed_output_transform = None
    runner.router = MagicMock()
    runner.router.select_experts.return_value = (
        torch.ones(6, 8),
        torch.zeros(6, 8, dtype=torch.int32),
    )
    local_shared = torch.full((6 // pcp_size, 6144), 5, dtype=torch.bfloat16)
    routed = torch.full((6, 6144), 2, dtype=torch.bfloat16)
    runner.routed_experts.forward_modular.return_value = routed
    runner._maybe_apply_shared_experts = MagicMock()
    group = MagicMock()
    group.reduce_scatter.side_effect = lambda x, dim: x.chunk(2, dim=dim)[0] * 2
    shared, output = runner._apply_quant_method(
        routed, torch.zeros(6, 8), None, shared_output=local_shared
    )
    with patch(
        "vllm_iluvatar.model_executor.layers.fused_moe.runner.ilu_moe_runner.get_pcp_group",
        return_value=group,
    ):
        shared, output = runner._maybe_combine(shared, output)
    assert shared is local_shared
    torch.testing.assert_close(
        shared + output, torch.full_like(local_shared, 5 + 2 * pcp_size)
    )
    runner._maybe_apply_shared_experts.assert_not_called()
    assert group.reduce_scatter.call_count == (pcp_size > 1)


@pytest.mark.parametrize(
    "decode",
    [False, True, None],
    ids=["dp-prefill", "dp-decode", "pcp-decode-no-metadata"],
)
@pytest.mark.parametrize("overlap", [False, True])
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
@pytest.mark.parametrize("fp8", [False, True])
def test_phase_schedule_uses_original_dispatch_and_join_before_gate(
    decode, overlap, dtype, fp8
):
    from types import SimpleNamespace

    import ixformer.inference.functions as ops

    runner = _make_stub_runner(in_dtype=dtype)
    runner.moe_config.moe_parallel_config.all2all_backend = "allgather_reducescatter"
    runner.routed_experts.quant_method.is_monolithic = False
    runner.routed_experts.quant_method.supports_prequantized_input = not fp8
    runner.routed_experts.quant_method.supports_prequant_fp8_dispatch = fp8
    runner.routed_experts.custom_routing_function = None
    runner.routed_input_transform = None
    runner._fse_fuse_gate = False
    runner._ag_shared_overlap_enabled = overlap
    runner._sequence_parallel_context = nullcontext
    runner._shared_can_reuse_routed_quant = lambda: False
    events = []
    x = torch.ones(3, 256, dtype=dtype)
    q = x.to(torch.float8_e4m3fn if fp8 else torch.int8)
    scale = torch.ones(3, 1)
    shared = x * 2

    def gate(value):
        events.append("gate")
        assert value.dtype == dtype
        return torch.ones(value.shape[0], 8), None

    def begin(value, *, overlap):
        events.append("shared")
        assert value is x
        assert overlap == runner._ag_shared_overlap_enabled
        return None

    def join(stream):
        events.append("join")
        return shared

    def dispatch(value, logits, ids):
        events.append("dispatch")
        if decode:
            assert value is x and logits is None
        else:
            assert value[0].dtype == q.dtype and value[2] == dtype
            torch.testing.assert_close(value[0].float(), q.float())
            torch.testing.assert_close(value[1], scale)
            assert logits is not None
        return value, logits, ids

    def apply(**kw):
        events.append("experts")
        assert kw["shared_output"] is shared
        assert kw["router_logits"] is not None
        return shared, x

    runner.gate = gate
    runner._shared_experts.begin_dispatch.side_effect = begin
    runner._shared_experts.end_dispatch.side_effect = join
    runner._maybe_dispatch = dispatch
    runner._apply_quant_method = apply
    runner._maybe_combine = lambda s, r: s + r
    if decode is None:
        from vllm.forward_context import get_forward_context, set_forward_context

        # Production context creation: PCP alone does not create DPMetadata.
        runner.moe_config.pcp_size = 2
        config = SimpleNamespace(
            parallel_config=SimpleNamespace(
                data_parallel_size=1,
                prefill_context_parallel_size=2,
                use_sequence_parallel_moe=False,
                is_moe_model=True,
            ),
            compilation_config=SimpleNamespace(
                fast_moe_cold_start=False,
                static_forward_context={},
            ),
        )
        context_scope = set_forward_context(
            SimpleNamespace(num_prefills=0, num_decode_tokens=3),
            config,
            num_tokens=3,
        )
        context_patch = nullcontext()
    else:
        context_scope = nullcontext()
        context_patch = patch(
            "vllm_iluvatar.model_executor.layers.fused_moe.runner.ilu_moe_runner.get_forward_context",
            return_value=SimpleNamespace(
                dp_metadata=SimpleNamespace(all_ranks_decode_only=decode)
            ),
        )

    def fp8_quant(output, source, output_scale):
        assert source is x
        output.copy_(q)
        output_scale.copy_(scale)

    with (
        context_scope,
        context_patch,
        patch.object(ops, "scaled_int8_quant", return_value=(q, scale)) as quant,
        patch.object(
            ops, "dynamic_scaled_fp8_quant", side_effect=fp8_quant
        ) as quant_fp8,
    ):
        if decode is None:
            assert get_forward_context().dp_metadata is None
        torch.testing.assert_close(runner._forward_impl(x, None, x), x * 3)
    assert quant.call_count == (not decode and not fp8)
    assert quant_fp8.call_count == (not decode and fp8)
    assert events == (
        ["shared", "dispatch", "join", "gate", "experts"]
        if decode
        else ["gate", "shared", "dispatch", "join", "experts"]
    )


@pytest.mark.parametrize("shared_width", [128, 256])
@pytest.mark.parametrize("gated", [False, True])
def test_shared_quant_reuse_requires_matching_input_shape(shared_width, gated):
    from types import SimpleNamespace

    import ixformer.inference.functions as ops

    runner = _make_stub_runner()
    runner.moe_config.moe_parallel_config.all2all_backend = "allgather_reducescatter"
    runner.routed_experts.quant_method.is_monolithic = False
    runner.routed_experts.quant_method.supports_prequantized_input = True
    runner.routed_experts.custom_routing_function = None
    runner.routed_input_transform = None
    runner.gate = None
    runner._fse_fuse_gate = False
    runner._sequence_parallel_context = nullcontext
    x = torch.arange(3, dtype=torch.bfloat16)[:, None].expand(3, 256).contiguous()
    shared_x = x[:, :shared_width]
    q, scale = torch.full_like(x, 7, dtype=torch.int8), torch.ones(3, 1)
    if gated:
        from vllm.model_executor.models.qwen2_moe import Qwen2MoeMLP

        from vllm_iluvatar.model_executor.layers.fused_moe.runner.ilu_shared_experts import (  # noqa: E501
            IluSharedExperts,
        )
        from vllm_iluvatar.model_executor.layers.quantization.backends.w8a8.linear import (  # noqa: E501
            IluW8A8Int8LinearBackend,
        )

        layer = Qwen2MoeMLP.__new__(Qwen2MoeMLP)
        torch.nn.Module.__init__(layer)
        layer.gate_up_proj = MagicMock(return_value=(shared_x, None))
        layer.gate_up_proj.scheme = MagicMock(
            spec=IluW8A8Int8LinearBackend, supports_dynamic_int8_input=True
        )
        layer.act_fn = torch.nn.Identity()
        layer.down_proj = MagicMock(return_value=(shared_x, None))
        layer.expert_gate = MagicMock(side_effect=lambda h: (h[:, :1], None))
        shared = IluSharedExperts.__new__(IluSharedExperts)
        torch.nn.Module.__init__(shared)
        shared._layer = layer
        shared.enable_dbo = False
        shared._output = [None]
        runner._shared_experts = shared
    else:
        runner._shared_can_reuse_routed_quant = lambda: True

    runner._maybe_dispatch = lambda x, logits, ids: (x, logits, ids)
    runner._apply_quant_method = MagicMock(return_value=(None, x))
    runner._maybe_combine = lambda shared, routed: routed
    with (
        patch(
            "vllm_iluvatar.model_executor.layers.fused_moe.runner.ilu_moe_runner.get_forward_context",
            return_value=SimpleNamespace(dp_metadata=None),
        ),
        patch.object(ops, "scaled_int8_quant", return_value=(q, scale)) as quant,
    ):
        runner._forward_impl(x, torch.zeros(3, 8), shared_x)
    quant.assert_called_once()
    routed = runner._apply_quant_method.call_args.kwargs
    if gated:
        assert layer.expert_gate.call_args.args[0] is shared_x
        torch.testing.assert_close(
            routed["shared_output"], shared_x.sigmoid() * shared_x
        )
        value = layer.gate_up_proj.call_args.args[0]
        if shared_width == 256:
            # Prequantized norm inputs retain their FP activation separately.
            prepared = runner._shared_input_for_int8(value, value, x, True)
            assert prepared.original is x and prepared.quantized is value
            assert runner._shared_input_for_int8(value, value, x, False) is x
    else:
        value = runner._shared_experts.begin_dispatch.call_args.args[0]
    if shared_width == 256:
        assert value is routed["hidden_states"]
        assert (
            value[0] is q
            and value[1].data_ptr() == scale.data_ptr()
            and value[2] == x.dtype
        )
    else:
        assert value is shared_x


@pytest.mark.parametrize("enabled", [False, True])
def test_runner_initializes_ag_shared_overlap_without_model_wiring(enabled):
    runner = _make_stub_runner()
    module = "vllm_iluvatar.model_executor.layers.fused_moe.runner.ilu_moe_runner"
    config = MagicMock()
    config.parallel_config.enable_elastic_ep = False
    with (
        patch.object(MoERunner, "__init__", return_value=None),
        patch(f"{module}.get_current_vllm_config", return_value=config),
        patch(f"{module}.envs.VLLM_ILU_MOE_AG_SHARED_OVERLAP", enabled),
        patch(f"{module}.envs.VLLM_ILU_MOE_SHARED_ROUTED_OVERLAP", False),
    ):
        IluMoERunner.__init__(runner)
    assert runner._ag_shared_overlap_enabled is enabled
    assert runner._shared_routed_overlap_enabled is False


@pytest.mark.parametrize("enabled", [False, True])
def test_runner_initializes_shared_routed_overlap_without_model_wiring(enabled):
    runner = _make_stub_runner()
    module = "vllm_iluvatar.model_executor.layers.fused_moe.runner.ilu_moe_runner"
    config = MagicMock()
    config.parallel_config.enable_elastic_ep = False
    with (
        patch.object(MoERunner, "__init__", return_value=None),
        patch(f"{module}.get_current_vllm_config", return_value=config),
        patch(f"{module}.envs.VLLM_ILU_MOE_AG_SHARED_OVERLAP", False),
        patch(f"{module}.envs.VLLM_ILU_MOE_SHARED_ROUTED_OVERLAP", enabled),
    ):
        IluMoERunner.__init__(runner)
    assert runner._shared_routed_overlap_enabled is enabled


def test_local_shared_routed_overlap_joins_after_experts():
    """DP=1/PCP=1: shared must stay on aux through routed, then join."""
    from types import SimpleNamespace

    import ixformer.inference.functions as ops

    runner = _make_stub_runner()
    runner.moe_config.moe_parallel_config.all2all_backend = "allgather_reducescatter"
    runner.moe_config.dp_size = 1
    runner.moe_config.pcp_size = 1
    runner.routed_experts.quant_method.is_monolithic = False
    runner.routed_experts.quant_method.supports_prequantized_input = False
    runner.routed_experts.custom_routing_function = None
    runner.routed_input_transform = None
    runner._fse_fuse_gate = False
    runner._ag_shared_overlap_enabled = False
    runner._shared_routed_overlap_enabled = True
    runner._sequence_parallel_context = nullcontext
    runner.gate = None
    events = []
    x = torch.ones(3, 256, dtype=torch.bfloat16)
    shared = x * 2

    def begin(value, *, overlap):
        events.append("shared")
        assert overlap is True
        return "aux"

    def join(stream):
        events.append("join")
        assert stream == "aux"
        return shared

    def dispatch(value, logits, ids):
        events.append("dispatch")
        return value, logits, ids

    def apply(**kw):
        events.append("experts")
        assert kw["shared_output"] is None
        assert kw["shared_experts_overlapping"] is True
        return None, x

    runner._shared_experts.begin_dispatch.side_effect = begin
    runner._shared_experts.end_dispatch.side_effect = join
    runner._maybe_dispatch = dispatch
    runner._apply_quant_method = apply
    runner._maybe_combine = lambda s, r: s + r
    with (
        patch(
            "vllm_iluvatar.model_executor.layers.fused_moe.runner.ilu_moe_runner.get_forward_context",
            return_value=SimpleNamespace(dp_metadata=None),
        ),
        patch.object(ops, "scaled_int8_quant") as quant,
    ):
        torch.testing.assert_close(runner._forward_impl(x, torch.zeros(3, 8), x), x * 3)
    quant.assert_not_called()
    assert events == ["shared", "dispatch", "experts", "join"]


def test_fused_ep_combine_rs_ag_falls_back_when_ixfd_group_missing(monkeypatch):
    """VLLM_ILU_MOE_EP_RS_TP_AG=1 must fall back cleanly when ixfd_group is None."""
    from types import SimpleNamespace

    from vllm_iluvatar.model_executor.layers.fused_moe.runner import (
        ilu_moe_runner as mod,
    )

    runner = _make_stub_runner()
    runner._quant_method.has_unpadded_output = False
    runner._maybe_pad_hidden_states = lambda pad_in, x: (x, None, None)
    runner._encode_layer_name = lambda: "layer0"
    local_tokens = 24
    sizes = [local_tokens, local_tokens]
    fused = torch.arange(sum(sizes) * 4, dtype=torch.bfloat16).reshape(sum(sizes), 4)
    shared = torch.ones((local_tokens, 4), dtype=torch.bfloat16)
    runner._forward_entry = lambda *args, **kwargs: (shared, fused.clone())
    runner._ilu_dp_chunk_sizes = lambda: sizes

    dp_group = SimpleNamespace(
        rank_in_group=1,
        reduce_scatterv=MagicMock(
            side_effect=lambda x, dim=0, sizes=None: x[local_tokens:].clone()
        ),
    )
    tp_group = SimpleNamespace(
        world_size=2,
        rank_in_group=0,
        ranks=[2, 3],
        device_communicator=SimpleNamespace(ixfd_group=None),
        all_reduce=MagicMock(side_effect=lambda x: x * 2),
    )
    ep_group = SimpleNamespace(
        world_size=4,
        rank_in_group=2,
        ranks=[0, 1, 2, 3],
        device_communicator=SimpleNamespace(ixfd_group=None),
        all_reduce=MagicMock(side_effect=lambda x: x),
    )
    monkeypatch.setattr(mod, "get_dp_group", lambda: dp_group)
    monkeypatch.setattr(mod, "get_tp_group", lambda: tp_group)
    monkeypatch.setattr(mod, "get_ep_group", lambda: ep_group)
    monkeypatch.setattr(mod.envs, "VLLM_ILU_MOE_EP_RS_TP_AG", True)
    monkeypatch.setattr(mod.envs, "VLLM_ILU_FUSE_EP_COMBINE", False)
    rs_mock = MagicMock()
    monkeypatch.setattr(mod.ixfd, "reduce_scatter_tensor", rs_mock)

    out = runner._forward_fused_ep_combine(
        torch.zeros((local_tokens, 4), dtype=torch.bfloat16),
        torch.zeros((local_tokens, 2), dtype=torch.bfloat16),
        None,
        shared,
    )
    rs_mock.assert_not_called()
    dp_group.reduce_scatterv.assert_called_once()
    tp_group.all_reduce.assert_called_once()
    torch.testing.assert_close(out, (fused[local_tokens:] + shared) * 2)


@pytest.mark.parametrize(
    "ep_ranks,expect_rs_ag", [([0, 1, 2, 3], True), ([0, 2, 1, 3], False)]
)
def test_fused_ep_combine_rs_ag_positive_and_topology_guard(
    monkeypatch, ep_ranks, expect_rs_ag
):
    """RS+AG runs only when EP ranks are TP-contiguous (ep_rank == dp_rank * tp + tp_rank)."""
    from types import SimpleNamespace

    from vllm_iluvatar.model_executor.layers.fused_moe.runner import (
        ilu_moe_runner as mod,
    )

    runner = _make_stub_runner()
    runner._quant_method.has_unpadded_output = False
    runner._maybe_pad_hidden_states = lambda pad_in, x: (x, None, None)
    runner._encode_layer_name = lambda: "layer0"
    local_tokens = 24
    sizes = [local_tokens, local_tokens]
    fused = torch.arange(sum(sizes) * 4, dtype=torch.bfloat16).reshape(sum(sizes), 4)
    shared = torch.ones((local_tokens, 4), dtype=torch.bfloat16)
    runner._forward_entry = lambda *args, **kwargs: (shared, fused.clone())
    runner._ilu_dp_chunk_sizes = lambda: sizes

    dp_group = SimpleNamespace(
        rank_in_group=1,
        reduce_scatterv=MagicMock(
            side_effect=lambda x, dim=0, sizes=None: x[local_tokens:].clone()
        ),
    )
    tp_group = SimpleNamespace(
        world_size=2,
        rank_in_group=0,
        ranks=[2, 3],
        device_communicator=SimpleNamespace(ixfd_group="tp_ixfd"),
        all_reduce=MagicMock(side_effect=lambda x: x * 2),
    )
    ep_group = SimpleNamespace(
        world_size=4,
        rank_in_group=2,
        ranks=ep_ranks,
        device_communicator=SimpleNamespace(ixfd_group="ep_ixfd"),
        all_reduce=MagicMock(side_effect=lambda x: x),
    )
    monkeypatch.setattr(mod, "get_dp_group", lambda: dp_group)
    monkeypatch.setattr(mod, "get_tp_group", lambda: tp_group)
    monkeypatch.setattr(mod, "get_ep_group", lambda: ep_group)
    monkeypatch.setattr(mod.envs, "VLLM_ILU_MOE_EP_RS_TP_AG", True)
    monkeypatch.setattr(mod.envs, "VLLM_ILU_FUSE_EP_COMBINE", False)

    def fake_rs(shard, full, group=None, async_op=True):
        assert group == "ep_ixfd"
        assert async_op is True
        shard.copy_(full[local_tokens : local_tokens + local_tokens // 2])

    def fake_ag(out, shard, group=None, async_op=True):
        assert group == "tp_ixfd"
        assert async_op is True
        out[: local_tokens // 2].copy_(shard)
        out[local_tokens // 2 :].copy_(shard)

    rs_mock = MagicMock(side_effect=fake_rs)
    ag_mock = MagicMock(side_effect=fake_ag)
    monkeypatch.setattr(mod.ixfd, "reduce_scatter_tensor", rs_mock)
    monkeypatch.setattr(mod.ixfd, "all_gather_into_tensor", ag_mock)

    out = runner._forward_fused_ep_combine(
        torch.zeros((local_tokens, 4), dtype=torch.bfloat16),
        torch.zeros((local_tokens, 2), dtype=torch.bfloat16),
        None,
        shared,
    )
    if expect_rs_ag:
        rs_mock.assert_called_once()
        ag_mock.assert_called_once()
        dp_group.reduce_scatterv.assert_not_called()
        tp_group.all_reduce.assert_not_called()
        first_half = (
            fused[local_tokens : local_tokens + local_tokens // 2]
            + shared[: local_tokens // 2]
        )
        torch.testing.assert_close(out, torch.cat([first_half, first_half], dim=0))
    else:
        rs_mock.assert_not_called()
        ag_mock.assert_not_called()
        dp_group.reduce_scatterv.assert_called_once()
        tp_group.all_reduce.assert_called_once()
        torch.testing.assert_close(out, (fused[local_tokens:] + shared) * 2)


def test_decode_switches_do_not_hijack_prefill_or_out_of_range_decode(monkeypatch):
    """Decode-only switches must keep Prefill/Mixed and out-of-range Decode on MoERunner.forward."""
    from types import SimpleNamespace

    from vllm_iluvatar.model_executor.layers.fused_moe.runner import (
        ilu_moe_runner as mod,
    )

    runner = _make_stub_runner(has_shared_experts=False)
    runner.__dict__["_ilu_fused_ep_combine_eligible_cached"] = True
    runner._fse_fuse_gate = False
    runner.routed_experts.quant_method.can_use_packed_int8_decode = (
        lambda _layer, hidden: hidden == 16
    )
    runner.routed_experts.expert_map = torch.zeros(4)
    runner.routed_experts.custom_routing_function = None
    runner.router = SimpleNamespace()

    dp_group = SimpleNamespace(rank_in_group=0)
    tp_group = SimpleNamespace(
        world_size=2,
        rank_in_group=0,
        ranks=[0, 1],
        device_communicator=SimpleNamespace(ixfd_group="tp_ixfd"),
    )
    ep_group = SimpleNamespace(
        world_size=4,
        rank_in_group=0,
        ranks=[0, 1, 2, 3],
        device_communicator=SimpleNamespace(ixfd_group="ep_ixfd"),
    )
    monkeypatch.setattr(mod, "get_dp_group", lambda: dp_group)
    monkeypatch.setattr(mod, "get_tp_group", lambda: tp_group)
    monkeypatch.setattr(mod, "get_ep_group", lambda: ep_group)
    monkeypatch.setattr(mod, "is_forward_context_available", lambda: True)
    monkeypatch.setattr(mod.envs, "VLLM_ILU_FUSE_EP_COMBINE", False)
    monkeypatch.setattr(mod.envs, "VLLM_ILU_MOE_PACKED_INT8_DECODE", True)
    monkeypatch.setattr(mod.envs, "VLLM_ILU_MOE_EP_RS_TP_AG", True)

    fused_mock = MagicMock(return_value="fused_path")
    base_mock = MagicMock(return_value="base_path")
    runner._forward_fused_ep_combine = fused_mock
    monkeypatch.setattr(MoERunner, "forward", base_mock)

    def run_case(all_ranks_decode_only, sizes):
        ctx = SimpleNamespace(
            dp_metadata=SimpleNamespace(
                all_ranks_decode_only=all_ranks_decode_only,
                num_tokens_across_dp_cpu=torch.tensor(sizes, dtype=torch.int32),
            )
        )
        monkeypatch.setattr(mod, "get_forward_context", lambda: ctx)
        x = torch.zeros((sizes[0], 16), dtype=torch.bfloat16)
        return runner.forward(x, torch.zeros((sizes[0], 4)))

    # Prefill stays on community/base path even if token count is in [18, 162].
    assert run_case(False, [24, 24]) == "base_path"
    assert fused_mock.call_count == 0
    # Out-of-range decode stays on base path.
    assert run_case(True, [4, 4]) == "base_path"
    assert fused_mock.call_count == 0
    # In-range all-ranks decode routes to fused EP combine.
    assert run_case(True, [24, 24]) == "fused_path"
    assert fused_mock.call_count == 1
    assert runner._ilu_in_fused_ep_combine is False


def test_packed_int8_decode_positive_path(monkeypatch):
    """Eligible all-ranks decode must pack -> all_gatherv -> unpack -> pass 3-tuple + pre_routed."""
    from types import SimpleNamespace

    from vllm_iluvatar.model_executor.layers.fused_moe import (
        ilu_int8_packed_prefill_dispatch as packed_mod,
    )
    from vllm_iluvatar.model_executor.layers.fused_moe.runner import (
        ilu_moe_runner as mod,
    )

    runner = _make_stub_runner(has_shared_experts=False)
    runner._fse_fuse_gate = False
    runner._ag_shared_overlap_enabled = False
    runner._shared_routed_overlap_enabled = False
    runner._sequence_parallel_context = nullcontext
    local_tokens, hidden, top_k = 24, 64, 4
    sizes = [local_tokens, local_tokens]
    runner._ilu_dp_chunk_sizes = lambda: sizes
    local_logits = torch.zeros((local_tokens, 8), dtype=torch.float32)
    runner.gate = MagicMock(return_value=(local_logits, None))
    local_tw = torch.full((local_tokens, top_k), 0.25, dtype=torch.float32)
    local_ti = torch.arange(local_tokens * top_k, dtype=torch.int32).view(
        local_tokens, top_k
    )
    runner.router = MagicMock()
    runner.router.select_experts.return_value = (local_tw, local_ti)
    runner.router._hash_indices_table = None
    runner.router.bias_vl = None
    runner.routed_experts.quant_method.can_use_packed_int8_decode = (
        lambda _layer, h: h == hidden
    )
    runner.routed_experts.expert_map = torch.zeros(4)
    runner.routed_experts.custom_routing_function = None

    dp_group = SimpleNamespace(
        rank_in_group=0,
        all_gatherv=MagicMock(
            side_effect=lambda pkt, dim=0, sizes=None: torch.cat([pkt, pkt], dim=0)
        ),
    )
    tp_group = SimpleNamespace(world_size=2)
    monkeypatch.setattr(mod, "get_dp_group", lambda: dp_group)
    monkeypatch.setattr(mod, "get_tp_group", lambda: tp_group)
    monkeypatch.setattr(mod.envs, "VLLM_ILU_MOE_PACKED_INT8_DECODE", True)
    monkeypatch.setattr(mod.envs, "VLLM_MOE_SKIP_PADDING", False)
    ctx = SimpleNamespace(dp_metadata=SimpleNamespace(all_ranks_decode_only=True))
    monkeypatch.setattr(mod, "get_forward_context", lambda: ctx)
    monkeypatch.setattr(
        packed_mod.ops,
        "moe_expand_input_dynamic_scaled_int8",
        lambda x, **kw: (
            torch.ones((x.shape[0], hidden), dtype=torch.int8),
            torch.full((x.shape[0],), 0.5, dtype=torch.float32),
        ),
    )

    seen = {}

    def apply_qm(**kw):
        seen.update(kw)
        return None, torch.zeros((sum(sizes), hidden), dtype=torch.bfloat16)

    runner._apply_quant_method = apply_qm
    x = torch.zeros((local_tokens, hidden), dtype=torch.bfloat16)
    runner._forward_impl_fused_ep_combine(x, torch.zeros((local_tokens, 8)), None, None)

    assert isinstance(seen["hidden_states"], tuple)
    gathered_pkt, scale_offset, dtype = seen["hidden_states"]
    assert gathered_pkt.shape[0] == sum(sizes)
    assert gathered_pkt.dtype == torch.int8
    assert scale_offset == hidden
    assert dtype == torch.bfloat16
    tw_out, ti_out = seen["pre_routed"]
    assert torch.equal(tw_out, torch.cat([local_tw, local_tw], dim=0))
    assert torch.equal(ti_out, torch.cat([local_ti, local_ti], dim=0))

    # Boundary check: 512 < sum(sizes) <= 2048 stays enabled; > 2048 falls back.
    assert (
        runner._ilu_can_use_packed_int8_decode(x, None, [96] * 8, decode_only=True)
        is True
    )
    assert (
        runner._ilu_can_use_packed_int8_decode(x, None, [257] * 8, decode_only=True)
        is False
    )


def test_fused_ep_combine_shared_experts_with_tp_reduce_skips_overlap_and_double_reduce(
    monkeypatch,
):
    """Shared experts with internal TP all_reduce must not overlap AG or get reduced twice."""
    from types import SimpleNamespace

    from vllm_iluvatar.model_executor.layers.fused_moe.runner import (
        ilu_moe_runner as mod,
    )

    runner = _make_stub_runner(has_shared_experts=True)
    runner._shared_experts._layer = SimpleNamespace(
        down_proj=SimpleNamespace(reduce_results=True)
    )
    runner._fse_fuse_gate = False
    runner._ag_shared_overlap_enabled = True
    runner._shared_routed_overlap_enabled = True
    runner._sequence_parallel_context = nullcontext
    local_tokens = 24
    sizes = [local_tokens, local_tokens]
    runner._ilu_dp_chunk_sizes = lambda: sizes
    runner.gate = MagicMock(
        side_effect=lambda x: (torch.zeros((x.shape[0], 4), dtype=x.dtype), None)
    )
    runner.routed_experts.quant_method.can_use_packed_int8_decode = (
        lambda _layer, _h: False
    )

    dp_group = SimpleNamespace(
        rank_in_group=0,
        all_gatherv=MagicMock(
            side_effect=lambda x, dim=0, sizes=None: torch.cat([x, x], dim=0)
        ),
        reduce_scatterv=MagicMock(
            side_effect=lambda x, dim=0, sizes=None: x[:local_tokens].clone()
        ),
    )
    tp_group = SimpleNamespace(
        world_size=2,
        rank_in_group=0,
        ranks=[0, 1],
        device_communicator=SimpleNamespace(ixfd_group=None),
        all_reduce=MagicMock(side_effect=lambda x: x * 2),
    )
    ep_group = SimpleNamespace(
        world_size=4,
        rank_in_group=0,
        ranks=[0, 1, 2, 3],
        device_communicator=SimpleNamespace(ixfd_group=None),
        all_reduce=MagicMock(side_effect=lambda x: x * 2),
    )
    monkeypatch.setattr(mod, "get_dp_group", lambda: dp_group)
    monkeypatch.setattr(mod, "get_tp_group", lambda: tp_group)
    monkeypatch.setattr(mod, "get_ep_group", lambda: ep_group)
    monkeypatch.setattr(mod.envs, "VLLM_ILU_MOE_PACKED_INT8_DECODE", False)
    monkeypatch.setattr(mod.envs, "VLLM_ILU_MOE_EP_RS_TP_AG", False)
    monkeypatch.setattr(mod.envs, "VLLM_ILU_FUSE_EP_COMBINE", True)
    ctx = SimpleNamespace(
        dp_metadata=SimpleNamespace(all_ranks_decode_only=True), is_padding=None
    )
    monkeypatch.setattr(mod, "get_forward_context", lambda: ctx)

    shared_out = torch.full((local_tokens, 4), 10.0, dtype=torch.bfloat16)
    fused_out = torch.full((sum(sizes), 4), 3.0, dtype=torch.bfloat16)
    runner._apply_quant_method = MagicMock(return_value=(shared_out, fused_out.clone()))
    runner._forward_impl_fused_ep_combine(
        torch.zeros((local_tokens, 4), dtype=torch.bfloat16),
        torch.zeros((local_tokens, 4), dtype=torch.bfloat16),
        torch.zeros((local_tokens, 4), dtype=torch.bfloat16),
        None,
    )
    # Must NOT launch shared_experts on aux stream concurrently with DP all_gatherv.
    runner._shared_experts.begin_dispatch.assert_not_called()

    # In _forward_fused_ep_combine, shared_out must be added AFTER EP all_reduce (not doubled).
    runner._quant_method.has_unpadded_output = False
    runner._maybe_pad_hidden_states = lambda pad_in, x: (x, None, None)
    runner._encode_layer_name = lambda: "layer0"
    runner._forward_entry = lambda *args, **kwargs: (shared_out, fused_out.clone())
    out = runner._forward_fused_ep_combine(
        torch.zeros((local_tokens, 4), dtype=torch.bfloat16),
        torch.zeros((local_tokens, 4), dtype=torch.bfloat16),
        None,
        shared_out,
    )
    # fused_out (3.0) * 2 (EP all_reduce) + shared_out (10.0) == 16.0 (not (3+10)*2 = 26).
    torch.testing.assert_close(out, torch.full_like(shared_out, 16.0))


@pytest.mark.parametrize(
    "reason",
    ["fse_fuse_gate", "skip_padding", "no_expert_map", "not_all_ranks_decode_only"],
)
def test_packed_int8_decode_guards(monkeypatch, reason):
    """Verify packed INT8 decode falls back on unsupported gate/padding/decode states."""
    from types import SimpleNamespace

    from vllm_iluvatar.model_executor.layers.fused_moe.runner import (
        ilu_moe_runner as mod,
    )

    runner = _make_stub_runner(has_shared_experts=False)
    runner._fse_fuse_gate = reason == "fse_fuse_gate"
    runner._combined_gate_weight = torch.ones((4, 16), dtype=torch.bfloat16)
    runner._maybe_fuse_gate_weights = MagicMock()
    runner._ag_shared_overlap_enabled = False
    runner._shared_routed_overlap_enabled = False
    runner._sequence_parallel_context = nullcontext
    runner.gate = MagicMock(
        side_effect=lambda x: (torch.zeros((x.shape[0], 4), dtype=x.dtype), None)
    )
    runner.router = MagicMock()
    runner.routed_experts.quant_method.can_use_packed_int8_decode = (
        lambda _layer, h: h == 16
    )
    runner.routed_experts.expert_map = (
        None if reason == "no_expert_map" else torch.zeros(4)
    )
    runner.routed_experts.custom_routing_function = None

    local_tokens = 24
    sizes = [local_tokens, local_tokens]
    runner._ilu_dp_chunk_sizes = lambda: sizes
    dp_group = SimpleNamespace(
        rank_in_group=0,
        all_gatherv=MagicMock(
            side_effect=lambda x, dim=0, sizes=None: torch.cat([x, x], dim=0)
        ),
    )
    monkeypatch.setattr(mod, "get_dp_group", lambda: dp_group)
    monkeypatch.setattr(mod.envs, "VLLM_ILU_MOE_PACKED_INT8_DECODE", True)
    monkeypatch.setattr(mod.envs, "VLLM_MOE_SKIP_PADDING", reason == "skip_padding")
    # Even if stream is capturing with decode attn_metadata, all_ranks_decode_only=False
    # must stay off the packed path so warmup and capture never split branches.
    monkeypatch.setattr(
        torch.cuda,
        "is_current_stream_capturing",
        lambda: reason == "not_all_ranks_decode_only",
    )
    ctx = SimpleNamespace(
        dp_metadata=SimpleNamespace(
            all_ranks_decode_only=(reason != "not_all_ranks_decode_only")
        ),
        attn_metadata=SimpleNamespace(num_prefills=0, num_decodes=local_tokens),
        is_padding=None,
    )
    monkeypatch.setattr(mod, "get_forward_context", lambda: ctx)

    seen = {}

    def apply_qm(**kw):
        seen.update(kw)
        return None, torch.zeros((sum(sizes), 16), dtype=torch.bfloat16)

    runner._apply_quant_method = apply_qm
    x = torch.zeros((local_tokens, 16), dtype=torch.bfloat16)
    runner._forward_impl_fused_ep_combine(x, torch.zeros((local_tokens, 4)), None, None)
    # Must NOT have passed packed 3-tuple or pre_routed metadata.
    assert isinstance(seen["hidden_states"], torch.Tensor)
    assert seen.get("pre_routed") is None


@pytest.mark.parametrize(
    ("backend_name", "layout", "w13_k_padded", "expect_fused"),
    [
        ("ixinfer_w4a8", "NN", None, True),
        ("ixmm_w4a8", "NN", None, True),
        ("ixinfer_w4a8", "TN", None, False),
        ("ixinfer_w4a8", "NN", 4160, False),
        ("ixmm_w4a8", "NN", 4160, False),
    ],
)
def test_online_quant_w4a8_packed_int8_decode_routing(
    monkeypatch, backend_name, layout, w13_k_padded, expect_fused
):
    """Online MoEComputeBindingMixin routes ivcore11 unpadded NN to packed decode, others fall back."""
    from types import SimpleNamespace

    from vllm_iluvatar.model_executor.layers.fused_moe.experts.ilu_compute_backend import (
        MoEComputeConfig,
        MoEComputeSelection,
    )
    from vllm_iluvatar.model_executor.layers.fused_moe.experts.ilu_ixinfer_w4a8 import (
        IxInferW4A8Backend,
    )
    from vllm_iluvatar.model_executor.layers.fused_moe.experts.ilu_ixmm_w4a8 import (
        IxMMW4A8Backend,
    )
    from vllm_iluvatar.model_executor.layers.fused_moe.runner import (
        ilu_moe_runner as mod,
    )
    from vllm_iluvatar.model_executor.layers.quantization.common.moe_compute_binding import (
        MoEComputeBindingMixin,
    )

    class _DummyOnlineW4A8Method(MoEComputeBindingMixin):
        def __init__(self):
            self.moe = SimpleNamespace(num_experts=288, ep_size=16)
            cfg = MoEComputeConfig(
                hidden=4096,
                intermediate=2048,
                local_num_experts=18,
                global_num_experts=288,
                activation="silu",
                limit=10.0,
                w13_k_padded=w13_k_padded,
            )
            sel = MoEComputeSelection(
                name=backend_name,
                layout=layout,
                arch="ivcore11",
            )
            cls = (
                IxInferW4A8Backend
                if backend_name == "ixinfer_w4a8"
                else IxMMW4A8Backend
            )
            self._compute = cls(cfg, sel)
            if isinstance(self._compute, IxInferW4A8Backend) and layout == "NN":
                self._compute._ixmm_decode_available = True

    online_method = _DummyOnlineW4A8Method()
    assert online_method.supports_packed_int8_decode is expect_fused

    runner = _make_stub_runner(has_shared_experts=False)
    runner.__dict__["_ilu_fused_ep_combine_eligible_cached"] = True
    runner._fse_fuse_gate = False
    runner.routed_experts.quant_method = online_method
    runner.routed_experts.expert_map = torch.zeros(18)
    runner.routed_experts.custom_routing_function = None
    runner.router = SimpleNamespace()

    monkeypatch.setattr(mod, "is_forward_context_available", lambda: True)
    monkeypatch.setattr(mod.envs, "VLLM_ILU_FUSE_EP_COMBINE", False)
    monkeypatch.setattr(mod.envs, "VLLM_ILU_MOE_PACKED_INT8_DECODE", True)
    monkeypatch.setattr(mod.envs, "VLLM_ILU_MOE_EP_RS_TP_AG", False)
    ctx = SimpleNamespace(
        dp_metadata=SimpleNamespace(
            all_ranks_decode_only=True,
            num_tokens_across_dp_cpu=torch.tensor([24, 24], dtype=torch.int32),
        )
    )
    monkeypatch.setattr(mod, "get_forward_context", lambda: ctx)

    fused_mock = MagicMock(return_value="fused_path")
    base_mock = MagicMock(return_value="base_path")
    runner._forward_fused_ep_combine = fused_mock
    monkeypatch.setattr(MoERunner, "forward", base_mock)

    x = torch.zeros((24, 4096), dtype=torch.bfloat16)
    expected = "fused_path" if expect_fused else "base_path"
    assert runner.forward(x, torch.zeros((24, 288))) == expected
    if expect_fused:
        fused_mock.assert_called_once()
        base_mock.assert_not_called()
    else:
        fused_mock.assert_not_called()
        base_mock.assert_called_once()


def test_hier_ep_combine_three_step_reduction():
    """Verify TP-RS -> DP-RS -> TP-AG matches global routed+shared sum."""
    runner = _make_stub_runner(has_shared_experts=True)
    runner.moe_config.dp_size = 2
    runner.moe_config.ep_size = 4
    runner.moe_config.hidden_dim = 8
    runner.moe_config.hidden_dim_unpadded = 8
    runner.moe_config.is_sequence_parallel = False
    runner.moe_config.skip_final_all_reduce = False
    runner.moe_config.moe_parallel_config.enable_eplb = False
    runner.routed_experts.quant_method.is_monolithic = False
    runner.routed_experts.quant_method.has_unpadded_output = False
    runner.routed_input_transform = None
    runner.routed_output_transform = None
    runner._ilu_elastic_ep = False
    runner.layer_name = "layer0"
    runner.router = MagicMock()
    runner.__dict__["_ilu_fused_ep_combine_cached"] = False
    runner.__dict__.pop("_ilu_hier_ep_combine_cached", None)

    tp_group = MagicMock()
    tp_group.world_size = 2
    dp_group = MagicMock()
    dp_group.world_size = 2
    dp_group.rank_in_group = 1

    tp_group.reduce_scatter.side_effect = lambda t, dim=-1: t[..., :4] * 2
    dp_group.reduce_scatterv.side_effect = lambda t, dim=0, sizes=None: t[2:4] * 2
    tp_group.all_gather.side_effect = lambda t, dim=-1: torch.cat([t, t], dim=-1)

    shared = torch.ones((2, 8), dtype=torch.bfloat16)
    fused = torch.full((4, 8), 3.0, dtype=torch.bfloat16)
    runner._forward_entry = MagicMock(return_value=(shared, fused))
    runner._ilu_dp_chunk_sizes = MagicMock(return_value=[2, 2])
    runner.apply_routed_input_transform = lambda h: (h, h)
    runner._maybe_pad_hidden_states = lambda p, h: (h, None, None)

    mod = "vllm_iluvatar.model_executor.layers.fused_moe.runner.ilu_moe_runner"
    with (
        patch(f"{mod}.ilu_envs.VLLM_ILU_HIER_EP_COMBINE", True),
        patch(f"{mod}.get_tp_group", return_value=tp_group),
        patch(f"{mod}.get_dp_group", return_value=dp_group),
        patch.object(
            IluMoERunner,
            "_fused_output_is_reduced",
            new_callable=PropertyMock,
            return_value=False,
        ),
        patch.object(
            IluMoERunner,
            "_kernel_handles_own_dispatch",
            new_callable=PropertyMock,
            return_value=False,
        ),
    ):
        assert runner._ilu_hier_ep_combine is True
        out = runner._forward_hier_ep_combine(
            torch.zeros((2, 8), dtype=torch.bfloat16), None, None, None
        )
    assert out.shape == (2, 8)
    assert torch.allclose(out, torch.full((2, 8), 16.0, dtype=torch.bfloat16))


def test_fused_ep_combine_composes_packed_int8_and_shared_overlap():
    """Fused EP combine composes packed INT8 decode AG with aux-stream shared overlap."""
    from types import SimpleNamespace

    runner = _make_stub_runner(has_shared_experts=True)
    runner.moe_config.dp_size = 2
    runner.moe_config.ep_size = 4
    runner.moe_config.pcp_size = 1
    runner.moe_config.tp_size = 1
    runner.moe_config.is_sequence_parallel = False
    runner.moe_config.moe_parallel_config.use_ep = True
    runner.routed_experts.quant_method.supports_prequantized_input = True
    runner.routed_experts.quant_method.supports_packed_int8_input = True
    runner.routed_experts.custom_routing_function = None
    runner.routed_input_transform = None
    runner._fse_fuse_gate = False
    runner._ag_shared_overlap_enabled = True
    runner._sequence_parallel_context = nullcontext

    x = torch.ones((2, 16), dtype=torch.bfloat16)
    q = torch.ones((2, 16), dtype=torch.int8)
    s = torch.ones((2, 1), dtype=torch.float32)
    shared_out = torch.full((2, 16), 2.0, dtype=torch.bfloat16)
    routed_out = torch.full((4, 16), 3.0, dtype=torch.bfloat16)
    events = []

    runner.gate = MagicMock(
        return_value=(torch.zeros((2, 4), dtype=torch.float32), None)
    )
    runner.gate.out_dtype = torch.float32
    runner.gate.gather_before_gate = False
    runner._can_pack_int8_dispatch = MagicMock(return_value=True)
    runner._prepare_routed_input = MagicMock(return_value=(q, s, torch.bfloat16))
    runner._shared_can_reuse_routed_quant = MagicMock(return_value=False)

    def _begin(inp, *, overlap):
        events.append(("begin_shared", overlap))
        return "aux_stream"

    def _dispatch(h, logits, ids):
        events.append(("packed_ag",))
        return h, logits, ids

    def _end(stream):
        events.append(("end_shared", stream))
        return shared_out

    def _apply(**kw):
        events.append(("apply", kw["shared_output"] is shared_out))
        return kw["shared_output"], routed_out

    runner._shared_experts.begin_dispatch.side_effect = _begin
    runner._dispatch_packed_int8 = _dispatch
    runner._shared_experts.end_dispatch.side_effect = _end
    runner._apply_quant_method = _apply

    dp_group = MagicMock()
    dp_group.rank_in_group = 0
    dp_meta = SimpleNamespace(
        all_ranks_decode_only=True,
        num_tokens_across_dp_cpu=torch.tensor([2, 2]),
    )
    mod = "vllm_iluvatar.model_executor.layers.fused_moe.runner.ilu_moe_runner"
    with (
        patch(f"{mod}.get_dp_group", return_value=dp_group),
        patch(f"{mod}.get_tp_group", return_value=SimpleNamespace(world_size=1)),
        patch(
            f"{mod}.get_forward_context",
            return_value=SimpleNamespace(dp_metadata=dp_meta),
        ),
        patch(f"{mod}._gathered_router_padding", return_value=nullcontext()),
    ):
        s_ret, r_ret = runner._forward_impl_fused_ep_combine(x, None, x, None)
    assert s_ret is shared_out
    assert r_ret is routed_out
    assert events == [
        ("begin_shared", True),
        ("packed_ag",),
        ("end_shared", "aux_stream"),
        ("apply", True),
    ]


def test_local_precomputed_shared_fuses_into_routed_reduce():
    runner = _make_stub_runner()
    runner.moe_config.pcp_size = 1
    runner.moe_config.moe_parallel_config.use_all2all_kernels = False
    runner.routed_experts.quant_method.is_monolithic = False
    runner.routed_output_transform = None
    runner.router = MagicMock()
    runner.router.select_experts.return_value = (
        torch.ones(6, 8),
        torch.zeros(6, 8, dtype=torch.int32),
    )
    local_shared = torch.full((6, 6144), 5, dtype=torch.bfloat16)
    routed = torch.full((6, 6144), 7, dtype=torch.bfloat16)
    runner.routed_experts.forward_modular.return_value = routed
    runner._maybe_apply_shared_experts = MagicMock()

    shared, output = runner._apply_quant_method(
        routed,
        torch.zeros(6, 8),
        None,
        shared_output=local_shared,
        fuse_shared_output=True,
    )
    assert shared is None
    assert output is routed
    call_kw = runner.routed_experts.forward_modular.call_args.kwargs
    assert call_kw["shared_experts_input"] is local_shared
    runner._maybe_apply_shared_experts.assert_not_called()


def test_unquantized_routed_output_scale_disables_pre_scale_shared_fusion():
    runner = _make_stub_runner()
    runner.moe_config.pcp_size = 1
    runner.moe_config.moe_parallel_config.use_all2all_kernels = False
    runner.routed_experts.quant_method.is_monolithic = False
    runner.routed_experts._ilu_output_scale = 0.5
    runner._is_unquantized_fused_moe_method = MagicMock(return_value=True)
    runner.routed_output_transform = None
    runner.router = MagicMock()
    runner.router.select_experts.return_value = (
        torch.ones(6, 8),
        torch.zeros(6, 8, dtype=torch.int32),
    )
    local_shared = torch.full((6, 6144), 5.0, dtype=torch.bfloat16)
    routed = torch.full((6, 6144), 10.0, dtype=torch.bfloat16)
    runner.routed_experts.forward_modular.return_value = routed

    shared, output = runner._apply_quant_method(
        routed,
        torch.zeros(6, 8),
        None,
        shared_output=local_shared,
        fuse_shared_output=True,
    )
    call_kw = runner.routed_experts.forward_modular.call_args.kwargs
    assert call_kw["shared_experts_input"] is None
    assert shared is local_shared
    out_shared, scaled_routed = runner._maybe_apply_routed_scale_to_output(
        shared, output
    )
    combined = scaled_routed + out_shared
    # Routed(10) * 0.5 + Shared(5) = 10.0 (NOT (10 + 5) * 0.5 = 7.5).
    assert torch.allclose(combined, torch.full((6, 6144), 10.0, dtype=torch.bfloat16))


def test_hier_ep_combine_avoids_tp_rescaling_already_reduced_shared():
    runner = _make_stub_runner(has_shared_experts=True)
    runner.moe_config.dp_size = 2
    runner.moe_config.ep_size = 4
    runner.moe_config.hidden_dim = 8
    runner.moe_config.hidden_dim_unpadded = 8
    runner.moe_config.is_sequence_parallel = False
    runner.moe_config.skip_final_all_reduce = False
    runner.moe_config.moe_parallel_config.enable_eplb = False
    runner.routed_experts.quant_method.is_monolithic = False
    runner.routed_experts.quant_method.has_unpadded_output = False
    runner.routed_input_transform = None
    runner.routed_output_transform = None
    runner._ilu_elastic_ep = False
    runner.layer_name = "layer0"
    runner.router = MagicMock()
    runner.__dict__["_ilu_fused_ep_combine_cached"] = False
    runner.__dict__.pop("_ilu_hier_ep_combine_cached", None)

    tp_group = MagicMock()
    tp_group.world_size = 2
    tp_group.reduce_scatter.side_effect = lambda t, dim=-1: t[..., :4] * 2
    tp_group.all_gather.side_effect = lambda t, dim=-1: torch.cat([t, t], dim=-1)

    dp_group = MagicMock()
    dp_group.world_size = 2
    dp_group.rank_in_group = 0
    dp_group.reduce_scatterv.side_effect = lambda t, dim=0, sizes=None: t[: sizes[0]]

    shared_val = torch.full((2, 8), 3.0, dtype=torch.bfloat16)
    routed_global = torch.full((4, 8), 5.0, dtype=torch.bfloat16)

    runner._ilu_dp_chunk_sizes = MagicMock(return_value=[2, 2])
    runner.apply_routed_input_transform = lambda h: (h, h)
    runner._maybe_pad_hidden_states = lambda p, h: (h, None, None)

    mod = "vllm_iluvatar.model_executor.layers.fused_moe.runner.ilu_moe_runner"
    with (
        patch(f"{mod}.ilu_envs.VLLM_ILU_HIER_EP_COMBINE", True),
        patch(f"{mod}.get_tp_group", return_value=tp_group),
        patch(f"{mod}.get_dp_group", return_value=dp_group),
        patch.object(
            IluMoERunner,
            "_fused_output_is_reduced",
            new_callable=PropertyMock,
            return_value=False,
        ),
        patch.object(
            IluMoERunner,
            "_kernel_handles_own_dispatch",
            new_callable=PropertyMock,
            return_value=False,
        ),
    ):
        # Case 1: shared_experts.reduce_results=True -> already reduced across TP.
        # Expected: routed(5)*2 + shared(3) = 13 (NOT (5+3)*2 = 16).
        runner._ilu_shared_experts_reduces_results = MagicMock(return_value=True)
        runner._forward_entry = MagicMock(
            return_value=(shared_val.clone(), routed_global.clone())
        )
        out_reduced = runner._forward_hier_ep_combine(
            torch.zeros((2, 8), dtype=torch.bfloat16), None, None, None
        )
        assert torch.allclose(
            out_reduced, torch.full((2, 8), 13.0, dtype=torch.bfloat16)
        )

        # Case 2: shared_experts.reduce_results=False -> partial sum reduced with routed.
        # Expected: (routed(5) + shared(3))*2 = 16.
        runner._ilu_shared_experts_reduces_results = MagicMock(return_value=False)
        runner._forward_entry = MagicMock(
            return_value=(shared_val.clone(), routed_global.clone())
        )
        out_partial = runner._forward_hier_ep_combine(
            torch.zeros((2, 8), dtype=torch.bfloat16), None, None, None
        )
        assert torch.allclose(
            out_partial, torch.full((2, 8), 16.0, dtype=torch.bfloat16)
        )


@pytest.mark.parametrize(
    "reason",
    [
        None,
        "legacy",
        "pcp",
        "transform",
        "large",
        "fp32",
        "no_defer",
        "no_overlap",
        "not_opted_in",
    ],
)
def test_packed_fp8_join_uses_local_dp_interval(monkeypatch, reason):
    """DP sizes are uneven. Fold once before combine, or keep the old join."""
    import ixformer.inference.functions as ops

    from vllm_iluvatar.model_executor.layers.fused_moe.experts.ilu_compute_backend import (
        ROUTED_PACKED_TAG,
        PackedSharedResidual,
    )
    from vllm_iluvatar.model_executor.layers.fused_moe.runner import (
        ilu_moe_runner as mod,
    )

    runner = _make_stub_runner()
    if reason != "not_opted_in":
        runner.fold_packed_shared_residual = True
    runner.moe_config.is_sequence_parallel = False
    runner.moe_config.pcp_size = 2 if reason == "pcp" else 1
    runner.routed_output_transform = MagicMock() if reason == "transform" else None
    runner._is_unquantized_fused_moe_method = lambda: False
    runner._ag_shared_overlap_enabled = reason != "no_overlap"
    runner._sequence_parallel_context = nullcontext
    runner.gate = MagicMock()
    runner.router = MagicMock(top_k=8)
    runner._try_fused_router_gate_topk = MagicMock(
        return_value=(torch.ones(2, 8), torch.zeros(2, 8, dtype=torch.int32))
    )
    backend = runner.routed_experts.quant_method._compute
    backend.name = "ixmm_fp4fp8"
    backend.local_num_experts = 32
    backend.supports_packed_residual = reason != "legacy"
    sizes = [3, 2, 60 if reason == "large" else 4]
    group = MagicMock(rank_in_group=1)
    group.all_gatherv.return_value = torch.zeros(sum(sizes), 208, dtype=torch.int8)
    context = MagicMock()
    context.dp_metadata.get_chunk_sizes_across_dp_rank.return_value = sizes
    monkeypatch.setattr(mod, "get_forward_context", lambda: context)
    monkeypatch.setattr(mod, "get_dp_group", lambda: group)
    monkeypatch.setattr(mod.ilu_envs, "VLLM_ILU_MOE_FUSED_UNPACK_INDEX_EXPAND", True)
    monkeypatch.setattr(
        mod.ilu_envs, "VLLM_ILU_MOE_PACKED_DEFER_SHARED_JOIN", reason != "no_defer"
    )
    monkeypatch.setattr(mod.ilu_envs, "VLLM_ILU_TP16_FP32_REDUCE", reason == "fp32")
    monkeypatch.setattr(mod.ilu_envs, "VLLM_ILU_FP8_MOE_NATIVE", False)
    monkeypatch.setattr(
        ops, "moe_ep_unpack_index_expand_fp8", MagicMock(), raising=False
    )
    monkeypatch.setattr(
        ops,
        "moe_ep_pack_fp8_routed",
        MagicMock(return_value=(torch.zeros(2, 208, dtype=torch.int8), None, None)),
        raising=False,
    )
    x = torch.ones(2, 128, dtype=torch.bfloat16)
    events = []
    runner._shared_experts = MagicMock()
    runner._shared_experts.end_dispatch.side_effect = (
        lambda stream: events.append("join") or x
    )

    def modular(*, x, **kwargs):
        tag = x[-1]
        events.append("routed")
        if reason is None:
            assert isinstance(tag, PackedSharedResidual)
            assert tag.row_offset == 3
            tag.join()
        else:
            assert tag == ROUTED_PACKED_TAG
        return torch.ones_like(x[0], dtype=torch.bfloat16)

    runner.routed_experts.forward_modular.side_effect = modular

    def combine(shared, routed):
        events.append("combine")
        return (shared, routed) if shared is not None else routed

    runner._maybe_combine = combine
    shared, _ = runner._forward_impl_decode_packed_fp8(x, None, True)
    assert (shared is None) == (reason is None)
    if reason in ("no_defer", "no_overlap"):
        assert events == ["join", "routed", "combine"]
    elif reason is None:
        assert events == ["routed", "join", "combine"]
    else:
        assert events == ["routed", "combine", "join"]
