# SPDX-License-Identifier: Apache-2.0
"""Tests for MoE decode optimizations: deferred shared add, router_gate_topk, mode1, routed_packed."""

from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch
import torch.nn.functional as F
from conftest import requires_cuda

from tests.conftest import requires_corex30
from vllm_iluvatar import envs as ilu_envs
from vllm_iluvatar.model_executor.layers.fused_moe.experts.ilu_ixmm_fp4fp8 import (
    IxMMFP4FP8Backend,
)
from vllm_iluvatar.model_executor.layers.fused_moe.runner.ilu_moe_runner import (
    IluMoERunner,
)
from vllm_iluvatar.model_executor.layers.quantization.common.moe_compute_binding import (
    ROUTED_PACKED_TAG,
    MoEComputeBindingMixin,
)


def _make_stub_runner(*, tp_size: int, ep_size: int, dp_size: int, use_ep: bool):
    runner = object.__new__(IluMoERunner)
    runner.moe_config = SimpleNamespace(
        in_dtype=torch.bfloat16,
        tp_size=tp_size,
        ep_size=ep_size,
        dp_size=dp_size,
        moe_parallel_config=SimpleNamespace(use_ep=use_ep),
        zero_expert_num=0,
    )
    runner.shared_experts_scaling_factor = 1.0
    runner.routed_experts = SimpleNamespace(_ilu_output_scale=1.0)
    runner._is_unquantized_fused_moe_method = lambda: False
    runner._ilu_defer_shared_add = False
    runner._ilu_deferred_shared_output = None
    return runner


@pytest.mark.parametrize(
    "tp_size,ep_size,dp_size,use_ep,expect_defer",
    [
        # TP1/DP16/EP16: attention TP == 1 -> safe to defer shared_output add.
        (1, 16, 16, True, True),
        # Pure single-rank (no EP, TP=1) -> safe to defer.
        (1, 1, 1, False, True),
        # TP2/DP8/EP16: expert tp_size=1 under EP, but attention TP=2 (ep != dp) -> MUST NOT defer!
        (1, 16, 8, True, False),
        # Explicit TP > 1 -> MUST NOT defer.
        (2, 1, 1, False, False),
    ],
)
def test_deferred_shared_output_guard(tp_size, ep_size, dp_size, use_ep, expect_defer):
    runner = _make_stub_runner(
        tp_size=tp_size, ep_size=ep_size, dp_size=dp_size, use_ep=use_ep
    )
    shared = torch.ones((4, 32), dtype=torch.bfloat16)
    fused = torch.full((4, 32), 2.0, dtype=torch.bfloat16)

    runner.begin_deferred_shared_add()
    ret_shared, ret_fused = runner._maybe_apply_routed_scale_to_output(shared, fused)
    deferred = runner.end_deferred_shared_add()

    assert ret_fused is fused
    if expect_defer:
        assert ret_shared is None
        assert deferred is shared
    else:
        assert ret_shared is shared
        assert deferred is None
    # Subsequent call after end_deferred_shared_add must not defer.
    ret_shared2, _ = runner._maybe_apply_routed_scale_to_output(shared, fused)
    assert ret_shared2 is shared


def test_deferred_shared_output_disabled_when_routed_output_transform_present():
    runner = _make_stub_runner(tp_size=1, ep_size=16, dp_size=16, use_ep=True)
    runner.routed_output_transform = lambda x: x * 2
    assert runner._has_routed_output_transform() is True

    shared = torch.ones((4, 32), dtype=torch.bfloat16)
    fused = torch.full((4, 32), 2.0, dtype=torch.bfloat16)
    runner.begin_deferred_shared_add()
    ret_shared, ret_fused = runner._maybe_apply_routed_scale_to_output(shared, fused)
    deferred = runner.end_deferred_shared_add()
    assert ret_shared is shared
    assert ret_fused is fused
    assert deferred is None


def test_ixmm_fp4fp8_glm54_decode_mode1(monkeypatch):
    monkeypatch.setenv("VLLM_ILU_V41_DECODE_MOE_MODE1", "0")
    monkeypatch.setenv("VLLM_ILU_GLM_DECODE_MOE_MODE1", "1")
    assert IxMMFP4FP8Backend._decode_mode(rows=64, hidden=6144, top_k=8) == 1
    assert IxMMFP4FP8Backend._decode_mode(rows=8192, hidden=6144, top_k=8) == 1
    assert IxMMFP4FP8Backend._decode_mode(rows=8193, hidden=6144, top_k=8) is None
    assert IxMMFP4FP8Backend._decode_mode(rows=64, hidden=4096, top_k=8) is None

    monkeypatch.setenv("VLLM_ILU_GLM_DECODE_MOE_MODE1", "0")
    assert IxMMFP4FP8Backend._decode_mode(rows=64, hidden=6144, top_k=8) is None


def test_moe_compute_binding_propagates_routed_packed_tag():
    seen = {}

    class _FakeCompute:
        hidden = 128
        supports_prequantized_fp8 = True
        supports_prequantized_int8 = False
        supports_packed_int8_prefill = False

        def workspace_spec(self, *args, **kwargs):
            return SimpleNamespace(allocate=lambda dev: None)

        def run_standard(
            self,
            x,
            weights,
            topk_weights,
            topk_ids,
            expert_map,
            *,
            quantized_input=None,
            output=None,
            **kw,
        ):
            seen["quantized_input"] = quantized_input
            seen["output_shape"] = tuple(output.shape)
            seen["output_dtype"] = output.dtype
            return output

    mixin = object.__new__(MoEComputeBindingMixin)
    mixin._compute = _FakeCompute()
    mixin._runtime_weights = None
    mixin.compute_source = "fp8"
    mixin._decode_workspace = lambda *a, **kw: None
    mixin._skip_sort = lambda *a, **kw: False

    layer = SimpleNamespace(expert_map=None)
    packed = torch.zeros((4, 256), dtype=torch.float8_e4m3fn)
    tw = torch.ones((4, 8), dtype=torch.float32)
    ti = torch.zeros((4, 8), dtype=torch.int32)
    out = mixin.apply(
        layer, (packed, 128, torch.bfloat16, ROUTED_PACKED_TAG), tw, ti, None, None
    )

    assert out.shape == (4, 128)
    assert seen["quantized_input"] == (packed, 128, ROUTED_PACKED_TAG)
    assert seen["output_dtype"] == torch.bfloat16


def test_fused_router_gate_topk_env_disable(monkeypatch):
    runner = object.__new__(IluMoERunner)
    monkeypatch.setenv("VLLM_ILU_FUSED_ROUTER_GATE_TOPK", "0")
    assert (
        runner._try_fused_router_gate_topk(torch.zeros((4, 128), dtype=torch.bfloat16))
        is None
    )
    assert ilu_envs.VLLM_ILU_FUSED_ROUTER_GATE_TOPK is False


@requires_corex30
def test_fused_router_gate_topk_gpu_parity(monkeypatch):
    from vllm.model_executor.layers.fused_moe.router.grouped_topk_router import (
        GroupedTopKRouter,
    )

    monkeypatch.setenv("VLLM_ILU_FUSED_ROUTER_GATE_TOPK", "1")
    torch.manual_seed(11)
    m, k, num_experts, top_k = 12, 512, 256, 8
    x = torch.randn((m, k), device="cuda", dtype=torch.bfloat16) * 0.2
    w = torch.randn((num_experts, k), device="cuda", dtype=torch.bfloat16) * 0.1
    bias = torch.randn((num_experts,), device="cuda", dtype=torch.float32) * 0.05

    router = object.__new__(GroupedTopKRouter)
    router.num_expert_group = 1
    router.topk_group = 1
    router.scoring_func = "sigmoid"
    router.top_k = top_k
    router.e_score_correction_bias = torch.nn.Parameter(bias, requires_grad=False)
    router.routed_scaling_factor = 2.5
    router.renormalize = True

    runner = object.__new__(IluMoERunner)
    runner.gate = SimpleNamespace(weight=w, bias=None)
    runner._fse_fuse_gate = False
    runner.routed_experts = SimpleNamespace(custom_routing_function=None)
    runner.router = router

    res = runner._try_fused_router_gate_topk(x, topk_indices_dtype=torch.int32)
    assert res is not None
    tw, ti = res

    logits = F.linear(x.float(), w.float())
    scores = logits.sigmoid()
    ref_ids = (scores + bias).topk(top_k, dim=-1).indices
    ref_w = scores.gather(1, ref_ids)
    ref_w = (ref_w / ref_w.sum(dim=-1, keepdim=True)) * 2.5

    assert torch.equal(ti.long(), ref_ids)
    assert torch.allclose(tw, ref_w, atol=2e-3, rtol=2e-3)


def test_fused_router_rejects_hash_indices_table(monkeypatch):
    import sys
    import types

    from vllm.model_executor.layers.fused_moe.router.fused_topk_bias_router import (
        FusedTopKBiasRouter,
    )

    from vllm_iluvatar.model_executor.layers.fused_moe.runner import (
        ilu_moe_runner as runner_mod,
    )

    class _FakeCudaTensor:
        """Minimal CUDA-like tensor shim so CPU tests exercise guards past L693."""

        def __init__(self, shape, dtype):
            self.shape = shape
            self.ndim = len(shape)
            self.dtype = dtype
            self.is_cuda = True
            self.device = torch.device("cpu")

        def is_contiguous(self):
            return True

        def data_ptr(self):
            return 64

    calls = []
    fake_ixmm = types.ModuleType("ixmm")
    fake_ixmm.__cuda_arch__ = "ivcore30"
    fake_ixmm.router_gate_topk_workspace_size = lambda *a, **kw: 0

    def _fake_router_gate_topk(*args, **kwargs):
        calls.append((args, kwargs))

    fake_ixmm.router_gate_topk = _fake_router_gate_topk
    monkeypatch.setitem(sys.modules, "ixmm", fake_ixmm)
    monkeypatch.setattr(
        runner_mod,
        "_alloc_ixmm_router_gate_topk_workspace",
        lambda device, m, num_experts, k: None,
    )
    monkeypatch.setenv("VLLM_ILU_FUSED_ROUTER_GATE_TOPK", "1")

    router = object.__new__(FusedTopKBiasRouter)
    router.scoring_func = "sigmoid"
    router.top_k = 8
    router.routed_scaling_factor = 1.0
    router.renormalize = True
    router._hash_indices_table = None

    runner = object.__new__(IluMoERunner)
    runner.gate = SimpleNamespace(
        weight=_FakeCudaTensor((16, 64), torch.bfloat16), bias=None
    )
    runner._fse_fuse_gate = False
    runner.routed_experts = SimpleNamespace(custom_routing_function=None)
    runner.router = router

    x = _FakeCudaTensor((2, 64), torch.bfloat16)

    # Control: without _hash_indices_table, all earlier guards pass and ixmm is called.
    out = runner._try_fused_router_gate_topk(x, topk_indices_dtype=torch.int32)
    assert out is not None
    assert len(calls) == 1

    # With _hash_indices_table set, the guard specifically rejects the fused path.
    calls.clear()
    router._hash_indices_table = torch.zeros((4,), dtype=torch.int32)
    assert runner._try_fused_router_gate_topk(x, topk_indices_dtype=torch.int32) is None
    assert len(calls) == 0


def test_deferred_shared_add_rejects_zero_expert_router():
    from vllm.model_executor.layers.fused_moe.router.zero_expert_router import (
        ZeroExpertRouter,
    )

    runner = object.__new__(IluMoERunner)
    runner._ilu_defer_shared_add = True
    runner._ilu_deferred_shared_output = None
    runner.routed_output_transform = None
    runner._is_unquantized_fused_moe_method = lambda: False
    runner.router = object.__new__(ZeroExpertRouter)
    runner.moe_config = SimpleNamespace(
        in_dtype=torch.bfloat16,
        tp_size=1,
        dp_size=16,
        ep_size=16,
        moe_parallel_config=SimpleNamespace(use_ep=True),
    )

    shared = torch.ones((2, 8), dtype=torch.bfloat16)
    routed = torch.zeros((2, 8), dtype=torch.bfloat16)
    out_shared, out_routed = runner._maybe_apply_routed_scale_to_output(shared, routed)
    assert out_shared is shared
    assert out_routed is routed
    assert runner._ilu_deferred_shared_output is None


@requires_cuda
def test_routed_int8_packet_roundtrip_and_layout():
    from vllm_iluvatar.model_executor.layers.fused_moe.runner.ilu_int8_router_pack import (
        RoutedInt8PacketLayout,
        pack_routed_int8_input,
        unpack_routed_int8_input,
    )

    torch.manual_seed(21)
    q = torch.randint(-128, 128, (8, 6144), dtype=torch.int8, device="cuda")
    scale = torch.randn((8,), dtype=torch.float32, device="cuda")
    tw = torch.randn((8, 8), dtype=torch.float32, device="cuda")
    ti = torch.randint(0, 256, (8, 8), dtype=torch.int32, device="cuda")

    packet, layout = pack_routed_int8_input(q, scale, tw, ti)
    assert layout == RoutedInt8PacketLayout(hidden=6144, top_k=8)
    assert packet.shape == (8, 6224)

    quantized, out_tw, out_ti = unpack_routed_int8_input(packet, layout, torch.bfloat16)
    assert quantized[0].dtype == torch.int8
    assert quantized[1] == 6144
    assert quantized[2] == torch.bfloat16
    assert torch.equal(out_tw.view(torch.int32), tw.view(torch.int32))
    assert torch.equal(out_ti, ti)


def test_dp_packed_routed_int8_dispatch_and_fallback(monkeypatch):
    from contextlib import nullcontext

    from vllm_iluvatar.model_executor.layers.fused_moe.runner import (
        ilu_int8_router_pack,
    )
    from vllm_iluvatar.model_executor.layers.fused_moe.runner import (
        ilu_moe_runner as runner_mod,
    )

    runner = object.__new__(IluMoERunner)
    runner._try_fused_router_gate_topk = lambda *a, **kw: None
    assert (
        runner._try_forward_impl_decode_packed_routed_int8(
            torch.zeros((4, 6144), dtype=torch.bfloat16), None, False
        )
        is None
    )

    seen = {}
    local_tw = torch.ones((2, 8), dtype=torch.float32)
    local_ti = torch.arange(16, dtype=torch.int32).view(2, 8)
    q = torch.zeros((2, 6144), dtype=torch.int8)
    scale = torch.ones((2,), dtype=torch.float32)
    fake_packet = torch.zeros((2, 6224), dtype=torch.uint8)
    fake_gathered = torch.zeros((4, 6224), dtype=torch.uint8)
    fake_layout = ilu_int8_router_pack.RoutedInt8PacketLayout(hidden=6144, top_k=8)
    global_tw = torch.ones((4, 8), dtype=torch.float32)
    global_ti = torch.arange(32, dtype=torch.int32).view(4, 8)

    class _FakeGroup:
        rank_in_group = 0
        world_size = 2

        def all_gatherv(self, tensor, dim=0, sizes=None):
            seen["ag_shape"] = tuple(tensor.shape)
            seen["ag_sizes"] = list(sizes)
            return fake_gathered

    class _FakeShared:
        def begin_dispatch(self, x, overlap=False):
            seen["shared_overlap"] = overlap
            return "fake_stream"

        def end_dispatch(self, stream):
            seen["shared_end_stream"] = stream
            return torch.full((2, 6144), 2.0, dtype=torch.bfloat16)

    runner._try_fused_router_gate_topk = lambda x, topk_indices_dtype=None: (
        local_tw,
        local_ti,
    )
    runner._prepare_routed_input = lambda h, sh, fp8=False: (q, scale, torch.bfloat16)
    runner._shared_can_reuse_routed_quant = lambda: True
    runner._sequence_parallel_context = lambda: nullcontext()
    runner._shared_experts = _FakeShared()
    runner._ag_shared_overlap_enabled = True
    runner.routed_experts = SimpleNamespace(
        quant_method=SimpleNamespace(topk_indices_dtype=torch.int32)
    )

    def _fake_apply(**kw):
        seen["apply_kw"] = kw
        return None, torch.ones((4, 6144), dtype=torch.bfloat16)

    runner._apply_quant_method = _fake_apply
    runner._maybe_combine = lambda sh, fused: fused[:2]

    monkeypatch.setattr(ilu_envs, "VLLM_ILU_MOE_PACKED_DEFER_SHARED_JOIN", True)
    monkeypatch.setattr(runner_mod, "get_dp_group", lambda: _FakeGroup())
    monkeypatch.setattr(
        runner_mod,
        "get_forward_context",
        lambda: SimpleNamespace(
            dp_metadata=SimpleNamespace(get_chunk_sizes_across_dp_rank=lambda: [2, 2])
        ),
    )
    monkeypatch.setattr(
        ilu_int8_router_pack,
        "pack_routed_int8_input",
        lambda *a, **kw: (fake_packet, fake_layout),
    )
    monkeypatch.setattr(
        ilu_int8_router_pack,
        "unpack_routed_int8_input",
        lambda pkt, lay, dt: (
            (pkt.view(torch.int8), lay.hidden, dt),
            global_tw,
            global_ti,
        ),
    )

    out = runner._try_forward_impl_decode_packed_routed_int8(
        torch.zeros((2, 6144), dtype=torch.bfloat16),
        torch.zeros((2, 6144), dtype=torch.bfloat16),
        True,
    )
    assert isinstance(out, tuple) and len(out) == 2
    assert seen["ag_shape"] == (2, 6224)
    assert seen["ag_sizes"] == [2, 2]
    assert seen["shared_overlap"] is True
    assert seen["shared_end_stream"] == "fake_stream"
    assert seen["apply_kw"]["router_logits"] is None
    assert seen["apply_kw"]["shared_experts_overlapping"] is True
    assert seen["apply_kw"]["precomputed_topk"] == (global_tw, global_ti)


def test_ixinfer_w4a8_ep_packed_ixmm_decode_handles_unpacked_fp32_scale(monkeypatch):
    from vllm_iluvatar.model_executor.layers.fused_moe.experts import (
        ilu_ixinfer_w4a8 as w4a8_mod,
    )

    calls = []
    fake_ops = SimpleNamespace(
        moe_compute_token_index_ep_packed_for_decode=lambda **kw: (
            torch.zeros((4,), dtype=torch.int32),
            torch.zeros((4,), dtype=torch.int32),
            torch.ones((4,), dtype=torch.float32),
            torch.tensor([0, 4], dtype=torch.int32),
            torch.tensor([4], dtype=torch.int32),
            torch.tensor([4], dtype=torch.int32),
        ),
        moe_expand_input_ep=lambda **kw: calls.append(("expand_ep", kw)),
        moe_w4a8_group_gemm_ixmm=lambda *a, **kw: calls.append(("gemm", kw)),
        activation_dynamic_scaled_int8=lambda *a, **kw: (
            torch.zeros((4, 16), dtype=torch.int8),
            torch.ones((4,), dtype=torch.float32),
        ),
        moe_output_reduce_sum_ep=lambda *a, **kw: torch.zeros(
            (2, 16), dtype=torch.bfloat16
        ),
    )
    monkeypatch.setattr(w4a8_mod, "ops", fake_ops)
    monkeypatch.setattr(w4a8_mod, "is_v4_weight", lambda w: False)

    exp = object.__new__(w4a8_mod.IxInferW4A8Backend)
    exp.hidden = 16
    exp.global_num_experts = 1
    exp.local_num_experts = 1
    monkeypatch.setattr(
        w4a8_mod.IxInferW4A8Backend,
        "weight_spec",
        property(lambda self: SimpleNamespace(code_multiplier=1.0)),
    )
    exp.config = SimpleNamespace(w13_k=16, w13_n=32, w2_k=16, w2_n=16, intermediate=16)
    exp.limit = None
    exp.output_scale = 1.0
    exp.local_range = lambda emap: (0, 1)

    x = torch.zeros((2, 16), dtype=torch.bfloat16)
    output = torch.zeros((2, 16), dtype=torch.bfloat16)
    q = torch.zeros((2, 16), dtype=torch.int8)
    s = torch.ones((2, 1), dtype=torch.float32)
    weights = SimpleNamespace(
        w13_weight=torch.zeros((1, 16, 16), dtype=torch.uint8),
        w2_weight=torch.zeros((1, 16, 8), dtype=torch.uint8),
        w13_weight_scale=torch.ones((1, 32), dtype=torch.bfloat16),
        w2_weight_scale=torch.ones((1, 16), dtype=torch.bfloat16),
    )

    class _WS(dict):
        def release(self, *names):
            pass

    workspace = _WS(
        layout=torch.zeros((8,), dtype=torch.int32),
        mapping=torch.zeros((4,), dtype=torch.int32),
        gemm1=torch.zeros((4, 32), dtype=torch.bfloat16),
        gemm2=torch.zeros((4, 16), dtype=torch.bfloat16),
        swiglu=torch.zeros((4, 16), dtype=torch.int8),
        swiglu_scale=torch.ones((4,), dtype=torch.float32),
    )

    exp._run_ep_packed_ixmm_decode(
        x=x,
        weights=weights,
        topk_weights=torch.ones((2, 2), dtype=torch.float32),
        topk_ids=torch.zeros((2, 2), dtype=torch.int32),
        expert_map=torch.zeros((1,), dtype=torch.int32),
        workspace=workspace,
        output=output,
        quantized_input=(q, s),
    )

    expand_calls = [kw for name, kw in calls if name == "expand_ep"]
    assert len(expand_calls) == 1
    assert expand_calls[0]["input_scale"].shape == (2,)
    assert expand_calls[0]["output_format"] == 0


def test_local_fused_router_gate_topk_requires_opt_in_and_ivcore11(monkeypatch):
    from contextlib import nullcontext

    from vllm_iluvatar.model_executor.layers.fused_moe.runner import (
        ilu_moe_runner as runner_mod,
    )

    runner = _make_stub_runner(tp_size=1, ep_size=1, dp_size=1, use_ep=False)
    runner.moe_config.pcp_size = 1
    runner.moe_config.dp_size = 1
    runner.moe_config.is_sequence_parallel = False
    runner.moe_config.moe_parallel_config.use_all2all_kernels = False
    runner.moe_config.moe_parallel_config.all2all_backend = "allgather_reducescatter"
    runner.routed_experts._ensure_moe_quant_config_init = lambda: None
    runner.routed_experts.quant_method = SimpleNamespace(
        is_monolithic=False,
        topk_indices_dtype=torch.int32,
        supports_prequant_fp8_dispatch=False,
    )
    runner._shared_experts = None
    runner._fse_fuse_gate = False
    runner._ag_shared_overlap_enabled = False
    runner._shared_routed_overlap_enabled = False
    runner.routed_input_transform = None
    runner.routed_output_transform = None
    runner._sequence_parallel_context = nullcontext
    runner._can_pack_int8_dispatch = lambda input_ids: False
    runner._can_pack_fp8_dispatch = lambda input_ids: False
    runner._apply_quant_method = lambda **kw: (None, kw["hidden_states"])
    runner._maybe_combine = lambda shared, out: out
    monkeypatch.setattr(
        runner_mod,
        "get_forward_context",
        lambda: SimpleNamespace(dp_metadata=None, attn_metadata=None),
    )

    called = {"fused": 0}
    runner._try_fused_router_gate_topk = lambda *a, **kw: (
        called.__setitem__("fused", called["fused"] + 1) or None
    )

    class _Gate:
        def __init__(self, opt_in: bool):
            if opt_in:
                self.supports_local_fused_router_gate_topk = True

        def __call__(self, x):
            return torch.zeros((x.shape[0], 4), dtype=torch.float32), None

    x = torch.zeros((4, 16), dtype=torch.bfloat16)

    # Case 1: without opt-in flag on gate -> never calls fused path.
    monkeypatch.setattr(runner_mod, "is_ivcore11", lambda: True)
    runner.gate = _Gate(opt_in=False)
    runner._forward_impl(x, x, None, None)
    assert called["fused"] == 0

    # Case 2: with opt-in flag on gate, but non-ivcore11 -> never calls fused path.
    monkeypatch.setattr(runner_mod, "is_ivcore11", lambda: False)
    runner.gate = _Gate(opt_in=True)
    runner._forward_impl(x, x, None, None)
    assert called["fused"] == 0

    # Case 3: with opt-in flag AND ivcore11 -> invokes fused path.
    monkeypatch.setattr(runner_mod, "is_ivcore11", lambda: True)
    runner._forward_impl(x, x, None, None)
    assert called["fused"] == 1
