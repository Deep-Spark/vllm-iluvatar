# SPDX-License-Identifier: Apache-2.0
"""Tests for decode packed INT8 routed MoE dispatch and direct strided router pack."""

from types import SimpleNamespace

import ixformer.inference.functions as ixf_ops
import pytest
import torch
from conftest import requires_corex30

from vllm_iluvatar.model_executor.kernels.linear.scaled_mm import (
    ilu_fp8_block_scaled_mm as fp8_mm,
)
from vllm_iluvatar.model_executor.layers.fused_moe.experts.ilu_compute_backend import (
    ROUTED_PACKED_TAG,
    MoEComputeConfig,
    MoEComputeSelection,
    MoEWeights,
    make_moe_compute,
)
from vllm_iluvatar.model_executor.layers.fused_moe.experts.ilu_ixmm_w4a8 import (
    IxMMW4A8Backend,
)
from vllm_iluvatar.model_executor.layers.fused_moe.ilu_fp8_packed_dispatch import (
    apply_packed_fp8_experts,
)
from vllm_iluvatar.model_executor.layers.quantization.common.moe_compute_binding import (
    MoEComputeBindingMixin,
)


def test_post_ln_pack_dtype_isolation():
    fp8_mm.clear_moe_post_ln_pack()
    hidden = torch.zeros((4, 64), dtype=torch.bfloat16)
    pack = torch.zeros((4, 192), dtype=torch.int8)
    q_sh = torch.zeros((4, 64), dtype=torch.float8_e4m3fn)
    s_sh = torch.ones((4,), dtype=torch.float32)

    fp8_mm.register_moe_post_ln_pack(
        hidden, pack, q_sh, s_sh, pack_dtype=torch.float8_e4m3fn
    )
    assert fp8_mm.lookup_moe_post_ln_pack(hidden) is not None
    assert (
        fp8_mm.lookup_moe_post_ln_pack(hidden, expected_pack_dtype=torch.float8_e4m3fn)
        is not None
    )
    assert (
        fp8_mm.lookup_moe_post_ln_pack(hidden, expected_pack_dtype=torch.int8) is None
    )

    fp8_mm.register_moe_post_ln_pack(hidden, pack, q_sh, s_sh, pack_dtype=torch.int8)
    assert (
        fp8_mm.lookup_moe_post_ln_pack(hidden, expected_pack_dtype=torch.int8)
        is not None
    )
    assert (
        fp8_mm.lookup_moe_post_ln_pack(hidden, expected_pack_dtype=torch.float8_e4m3fn)
        is None
    )
    fp8_mm.unregister_moe_post_ln_pack(hidden)
    assert fp8_mm.lookup_moe_post_ln_pack(hidden) is None


def test_moe_compute_binding_supports_decode_packed_int8_routed_dispatch():
    class _DummyMethod(MoEComputeBindingMixin):
        compute_source = "dummy"

        def __init__(self, compute):
            self._compute = compute

    cfg_unpadded = MoEComputeConfig(
        hidden=6144,
        intermediate=2048,
        local_num_experts=16,
        global_num_experts=256,
        activation="silu",
    )
    cfg_padded = IxMMW4A8Backend.padded_config(
        MoEComputeConfig(
            hidden=608,
            intermediate=288,
            local_num_experts=4,
            global_num_experts=4,
            activation="silu",
        )
    )
    be_w4a8_30 = make_moe_compute(
        cfg_unpadded, MoEComputeSelection("ixmm_w4a8", "NN", "ivcore30")
    )
    be_w4a8_30_pad = make_moe_compute(
        cfg_padded, MoEComputeSelection("ixmm_w4a8", "NN", "ivcore30")
    )
    be_w4a8_11 = make_moe_compute(
        cfg_unpadded, MoEComputeSelection("ixmm_w4a8", "NN", "ivcore11")
    )
    assert _DummyMethod(be_w4a8_30).supports_decode_packed_int8_routed_dispatch is True
    assert (
        _DummyMethod(be_w4a8_30_pad).supports_decode_packed_int8_routed_dispatch
        is False
    )
    assert _DummyMethod(be_w4a8_11).supports_decode_packed_int8_routed_dispatch is False
    assert _DummyMethod(None).supports_decode_packed_int8_routed_dispatch is False


@requires_corex30
@pytest.mark.parametrize("use_ep", [False, True])
def test_ixmm_w4a8_routed_packed_matches_unpacked_and_strided_router(
    monkeypatch, use_ep
):
    monkeypatch.setenv("VLLM_ILU_MOE_W4A8_PANEL4D", "1")
    import ixmm

    torch.manual_seed(43)
    m, hidden, inter, top_k = 12, 6144, 2048, 8
    local_e = 8
    global_e = 32 if use_ep else local_e
    ep_rank = 1 if use_ep else 0

    cfg = MoEComputeConfig(
        hidden=hidden,
        intermediate=inter,
        local_num_experts=local_e,
        global_num_experts=global_e,
        ep_rank=ep_rank,
        activation="silu",
    )
    be = make_moe_compute(cfg, MoEComputeSelection("ixmm_w4a8", "NN", "ivcore30"))

    rng = torch.Generator(device="cpu").manual_seed(47)
    w13 = torch.randint(
        -128, 128, (local_e, hidden, inter), generator=rng, dtype=torch.int8
    ).cuda()
    w13_s = (
        torch.rand((local_e, 1, 2 * inter), generator=rng, dtype=torch.float32) * 0.02
        + 0.005
    ).cuda()
    w2 = torch.randint(
        -128, 128, (local_e, inter, hidden // 2), generator=rng, dtype=torch.int8
    ).cuda()
    w2_s = (
        torch.rand((local_e, 1, hidden), generator=rng, dtype=torch.float32) * 0.02
        + 0.005
    ).cuda()
    layer = torch.nn.Module()
    layer.register_parameter("w13_weight", torch.nn.Parameter(w13, requires_grad=False))
    layer.register_parameter(
        "w13_weight_scale", torch.nn.Parameter(w13_s, requires_grad=False)
    )
    layer.register_parameter("w2_weight", torch.nn.Parameter(w2, requires_grad=False))
    layer.register_parameter(
        "w2_weight_scale", torch.nn.Parameter(w2_s, requires_grad=False)
    )
    weights = be.prepare_runtime_weights(
        layer, MoEWeights.from_layer(layer, be.weight_spec)
    )
    assert weights.w13_weight.ndim == 4 and weights.w2_weight.ndim == 4

    # 1. Post-LN fused dual quant (INT8 pack_local + FP8 shared_prequant)
    x_in = torch.randn((m, hidden), generator=rng, dtype=torch.bfloat16).cuda()
    res_in = torch.randn((m, hidden), generator=rng, dtype=torch.bfloat16).cuda()
    ln_w = torch.ones((hidden,), dtype=torch.bfloat16, device="cuda")
    pack_row_bytes = ((hidden + 16 + 8 * top_k + 63) // 64) * 64
    pack_direct = torch.zeros((m, pack_row_bytes), dtype=torch.int8, device="cuda")
    normed = torch.empty_like(x_in)
    normed, _, q_sh, s_sh = ixf_ops.fused_add_rms_norm_fp8_quant(
        x_in,
        ln_w,
        1e-5,
        residual=res_in.clone(),
        extra_add=None,
        norm_out=normed,
        pack_out=pack_direct,
        pack_dtype=torch.int8,
    )
    assert q_sh.dtype == torch.float8_e4m3fn and s_sh.dtype == torch.float32
    pack_ref = pack_direct.clone()

    # 2. Direct strided router_gate_topk into pack_local vs separate + meta_only
    gate_w = torch.randn((global_e, hidden), generator=rng, dtype=torch.bfloat16).cuda()
    ws_sz = int(ixmm.router_gate_topk_workspace_size(m, global_e, hidden))
    router_ws = torch.empty((max(ws_sz, 1),), dtype=torch.uint8, device="cuda")
    meta_w_off = hidden + 16
    meta_i_off = meta_w_off + 4 * top_k
    direct_tw = pack_direct[:, meta_w_off : meta_w_off + 4 * top_k].view(torch.float32)
    direct_ti = pack_direct[:, meta_i_off : meta_i_off + 4 * top_k].view(torch.int32)
    ixmm.router_gate_topk(
        normed,
        gate_w,
        direct_tw,
        direct_ti,
        top_k,
        workspace=router_ws,
        scoring_func="sigmoid",
        renormalize=True,
    )

    ref_tw = torch.empty((m, top_k), dtype=torch.float32, device="cuda")
    ref_ti = torch.empty((m, top_k), dtype=torch.int32, device="cuda")
    ixmm.router_gate_topk(
        normed,
        gate_w,
        ref_tw,
        ref_ti,
        top_k,
        workspace=router_ws,
        scoring_func="sigmoid",
        renormalize=True,
    )
    ixf_ops.moe_ep_pack_fp8_meta_only(pack_ref, ref_tw, ref_ti, hidden)
    assert torch.equal(pack_direct, pack_ref)

    # 3. Compare IxMMW4A8Backend ROUTED_PACKED_TAG vs unpacked standard path
    expert_map = None
    if use_ep:
        expert_map = torch.full((global_e,), -1, dtype=torch.int32, device="cuda")
        expert_map[ep_rank * local_e : (ep_rank + 1) * local_e] = torch.arange(
            local_e, dtype=torch.int32, device="cuda"
        )

    ws = be.workspace_spec(m * top_k, torch.bfloat16, batched=False).allocate(
        normed.device
    )
    out_unpacked = torch.empty((m, hidden), dtype=torch.bfloat16, device="cuda")
    be.run_standard(
        pack_ref[:, :hidden].contiguous(),
        weights,
        ref_tw,
        ref_ti,
        expert_map,
        workspace=ws,
        output=out_unpacked,
        quantized_input=(
            pack_ref[:, :hidden].contiguous(),
            pack_ref[:, hidden : hidden + 4]
            .contiguous()
            .view(torch.float32)
            .reshape(-1),
        ),
    )

    out_packed = torch.empty((m, hidden), dtype=torch.bfloat16, device="cuda")
    tw_scratch = torch.empty((m, top_k), dtype=torch.float32, device="cuda")
    ti_dummy = torch.empty((m, top_k), dtype=torch.int32, device="cuda")
    be.run_standard(
        pack_direct,
        weights,
        tw_scratch,
        ti_dummy,
        expert_map,
        workspace=ws,
        output=out_packed,
        quantized_input=(pack_direct, hidden, ROUTED_PACKED_TAG),
    )
    torch.testing.assert_close(out_packed, out_unpacked, atol=1e-2, rtol=1e-2)

    # 4. Fallback apply_packed_fp8_experts(..., payload_dtype=torch.int8) parity
    class _Binding(MoEComputeBindingMixin):
        compute_source = "FP8"

        def __init__(self, compute, runtime_weights):
            self._compute = compute
            self._runtime_weights = runtime_weights

    method = _Binding(be, weights)
    fake_layer = SimpleNamespace(
        expert_map=expert_map,
        forward_modular=lambda x,
        topk_weights,
        topk_ids,
        shared_experts,
        shared_experts_input: (
            method.apply(
                fake_layer,
                x,
                topk_weights,
                topk_ids,
                shared_experts,
                shared_experts_input,
            )
        ),
    )
    out_fallback = apply_packed_fp8_experts(
        fake_layer,
        pack_direct,
        hidden,
        top_k,
        torch.bfloat16,
        payload_dtype=torch.int8,
    )
    assert torch.equal(out_fallback, out_unpacked)

    # 5. CUDA Graph capture + replay of ROUTED_PACKED_TAG path
    out_graph = torch.empty((m, hidden), dtype=torch.bfloat16, device="cuda")
    stream = torch.cuda.Stream()
    with torch.cuda.stream(stream):
        be.run_standard(
            pack_direct,
            weights,
            tw_scratch,
            ti_dummy,
            expert_map,
            workspace=ws,
            output=out_graph,
            quantized_input=(pack_direct, hidden, ROUTED_PACKED_TAG),
        )
    torch.cuda.synchronize()
    out_graph.zero_()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=stream):
        be.run_standard(
            pack_direct,
            weights,
            tw_scratch,
            ti_dummy,
            expert_map,
            workspace=ws,
            output=out_graph,
            quantized_input=(pack_direct, hidden, ROUTED_PACKED_TAG),
        )
    graph.replay()
    torch.cuda.synchronize()
    assert torch.equal(out_graph, out_packed)

    # Mutate activations and routes in-place, replay graph, and verify exact match with fresh eager
    x_new = torch.randn((m, hidden), generator=rng, dtype=torch.bfloat16).cuda()
    ixf_ops.fused_add_rms_norm_fp8_quant(
        x_new,
        ln_w,
        1e-5,
        norm_out=x_new,
        pack_out=pack_direct,
        pack_dtype=torch.int8,
    )
    ixmm.router_gate_topk(
        x_new,
        gate_w,
        direct_tw,
        direct_ti,
        top_k,
        workspace=router_ws,
        renormalize=True,
        scoring_func="sigmoid",
    )
    out_eager_new = be.run_standard(
        pack_direct,
        weights,
        tw_scratch,
        ti_dummy,
        expert_map,
        workspace=ws,
        quantized_input=(pack_direct, hidden, ROUTED_PACKED_TAG),
    )
    out_graph.zero_()
    graph.replay()
    torch.cuda.synchronize()
    assert torch.equal(out_graph, out_eager_new)
    assert not torch.equal(out_graph, out_packed)


def test_runner_can_pack_int8_dispatch_opt_in(monkeypatch):
    from vllm_iluvatar.model_executor.layers.fused_moe.runner.ilu_moe_runner import (
        IluMoERunner,
    )

    runner = SimpleNamespace(
        _quant_method=SimpleNamespace(
            supports_decode_packed_fp8_dispatch=False,
            supports_decode_packed_int8_routed_dispatch=True,
        ),
        moe_config=SimpleNamespace(
            pcp_size=1,
            tp_size=1,
            is_sequence_parallel=False,
        ),
        _ilu_elastic_ep=False,
        routed_input_transform=None,
        gate=object(),
        _fse_fuse_gate=False,
        routed_experts=SimpleNamespace(custom_routing_function=None),
        do_naive_dispatch_combine=True,
    )
    monkeypatch.delenv("VLLM_ILU_MOE_DECODE_PREQUANT_INT8", raising=False)
    assert IluMoERunner._can_pack_fp8_dispatch(runner, input_ids=None) is False
    monkeypatch.setenv("VLLM_ILU_MOE_DECODE_PREQUANT_INT8", "1")
    assert IluMoERunner._can_pack_fp8_dispatch(runner, input_ids=None) is True
    assert IluMoERunner._can_pack_fp8_dispatch(runner, input_ids=object()) is False


@requires_corex30
def test_runner_fused_router_gate_topk_direct_strided_pack():
    from vllm.model_executor.layers.fused_moe.router.grouped_topk_router import (
        GroupedTopKRouter,
    )

    from vllm_iluvatar.model_executor.layers.fused_moe.runner.ilu_moe_runner import (
        IluMoERunner,
    )

    m, hidden, num_experts, top_k = 6, 6144, 64, 8
    rng = torch.Generator(device="cpu").manual_seed(61)
    hidden_states = torch.randn((m, hidden), generator=rng, dtype=torch.bfloat16).cuda()
    gate_w = torch.randn(
        (num_experts, hidden), generator=rng, dtype=torch.bfloat16
    ).cuda()
    bias = torch.randn((num_experts,), generator=rng, dtype=torch.float32).cuda()

    class _StubRouter(GroupedTopKRouter):
        def __init__(self):
            self.top_k = top_k
            self.num_expert_group = 1
            self.topk_group = 1
            self.scoring_func = "sigmoid"
            self.e_score_correction_bias = torch.nn.Parameter(bias, requires_grad=False)
            self.routed_scaling_factor = 2.5
            self.renormalize = True
            self.eplb_state = None
            self.capture_fn = None
            self.num_fused_shared_experts = 0
            self._hash_indices_table = None
            self.bias_vl = None

    router = _StubRouter()
    runner = SimpleNamespace(
        gate=SimpleNamespace(weight=gate_w, bias=None),
        _fse_fuse_gate=False,
        routed_experts=SimpleNamespace(custom_routing_function=None),
        router=router,
    )

    pack_row_bytes = ((hidden + 16 + 8 * top_k + 63) // 64) * 64
    pack_direct = torch.zeros((m, pack_row_bytes), dtype=torch.int8, device="cuda")
    meta_w_off = hidden + 16
    meta_i_off = meta_w_off + 4 * top_k
    direct_tw = pack_direct[:, meta_w_off : meta_w_off + 4 * top_k].view(torch.float32)
    direct_ti = pack_direct[:, meta_i_off : meta_i_off + 4 * top_k].view(torch.int32)

    out_direct = IluMoERunner._try_fused_router_gate_topk(
        runner,
        hidden_states,
        topk_indices_dtype=torch.int32,
        topk_weights_out=direct_tw,
        topk_ids_out=direct_ti,
    )
    assert out_direct is not None
    assert out_direct[0].data_ptr() == direct_tw.data_ptr()
    assert out_direct[1].data_ptr() == direct_ti.data_ptr()

    out_ref = IluMoERunner._try_fused_router_gate_topk(
        runner, hidden_states, topk_indices_dtype=torch.int32
    )
    assert out_ref is not None
    assert torch.equal(out_direct[0], out_ref[0])
    assert torch.equal(out_direct[1], out_ref[1])
