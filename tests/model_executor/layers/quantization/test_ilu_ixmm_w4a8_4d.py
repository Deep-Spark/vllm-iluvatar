# SPDX-License-Identifier: Apache-2.0
"""Tests for ivcore30 W4A8 NN 4D panel-512 pre-swizzle across IxMM backends."""

import pytest
import torch
from compressed_tensors.quantization import (
    QuantizationArgs,
    QuantizationStrategy,
    QuantizationType,
)
from conftest import requires_corex30, requires_cuda
from vllm.model_executor.layers.fused_moe import (
    FusedMoEConfig,
    FusedMoEParallelConfig,
    MoEActivation,
)
from vllm.model_executor.layers.fused_moe.modular_kernel import ExpertTokensMetadata

from vllm_iluvatar.model_executor.layers.fused_moe.experts.ilu_compute_backend import (
    MoEComputeConfig,
    MoEComputeSelection,
    MoEWeights,
    make_moe_compute,
)
from vllm_iluvatar.model_executor.layers.fused_moe.experts.ilu_ixmm_w4a8 import (
    IxMMW4A8Backend,
    maybe_preswizzle_w4a8_4d,
    unswizzle_w4a8_4d,
    w4a8_nn_weight_kn,
)
from vllm_iluvatar.model_executor.layers.quantization.backends.w4a8.nn_experts import (
    IluMoEBatchedExpertsW4A8NN,
    IluMoEStandardExpertsW4A8NN,
)
from vllm_iluvatar.model_executor.layers.quantization.backends.w4a8.nn_moe import (
    IluW4A8NNMoEMethod,
)


def _make_backend(
    arch: str, *, hidden: int = 6144, intermediate: int = 2048, experts: int = 2
):
    cfg = MoEComputeConfig(
        hidden=hidden,
        intermediate=intermediate,
        local_num_experts=experts,
        global_num_experts=experts,
        activation="silu",
    )
    return make_moe_compute(cfg, MoEComputeSelection("ixmm_w4a8", "NN", arch))


def _make_layer_and_weights(
    backend: IxMMW4A8Backend, *, device: str, seed: int = 7
) -> tuple[torch.nn.Module, MoEWeights]:
    g = torch.Generator(device="cpu").manual_seed(seed)
    e = backend.local_num_experts
    h, i = backend.hidden, backend.intermediate
    w13 = torch.randint(-128, 128, (e, h, i), generator=g, dtype=torch.int8).to(device)
    w13_s = (
        torch.rand((e, 1, 2 * i), generator=g, dtype=torch.float32) * 0.05 + 0.01
    ).to(device)
    w2 = torch.randint(-128, 128, (e, i, h // 2), generator=g, dtype=torch.int8).to(
        device
    )
    w2_s = (torch.rand((e, 1, h), generator=g, dtype=torch.float32) * 0.05 + 0.01).to(
        device
    )

    layer = torch.nn.Module()
    layer.register_parameter("w13_weight", torch.nn.Parameter(w13, requires_grad=False))
    layer.register_parameter(
        "w13_weight_scale", torch.nn.Parameter(w13_s, requires_grad=False)
    )
    layer.register_parameter("w2_weight", torch.nn.Parameter(w2, requires_grad=False))
    layer.register_parameter(
        "w2_weight_scale", torch.nn.Parameter(w2_s, requires_grad=False)
    )
    return layer, MoEWeights.from_layer(layer, backend.weight_spec)


def test_validate_weights_4d_arch_contract():
    be30 = _make_backend("ivcore30", hidden=2048, intermediate=1024, experts=2)
    be11 = _make_backend("ivcore11", hidden=2048, intermediate=1024, experts=2)

    w13_4d = torch.zeros((2, 4, 2048, 256), dtype=torch.int8)
    w13_s = torch.ones((2, 1, 2048), dtype=torch.float32)
    w2_4d = torch.zeros((2, 4, 1024, 256), dtype=torch.int8)
    w2_s = torch.ones((2, 1, 2048), dtype=torch.float32)
    weights_4d = MoEWeights(be30.weight_spec, w13_4d, w13_s, w2_4d, w2_s)

    be30.validate_weights(weights_4d)
    with pytest.raises(ValueError, match="expected weight"):
        be11.validate_weights(weights_4d)

    bad_w13 = torch.zeros((2, 8, 2048, 128), dtype=torch.int8)
    with pytest.raises(ValueError, match="expected weight"):
        be30.validate_weights(MoEWeights(be30.weight_spec, bad_w13, w13_s, w2_4d, w2_s))

    # Small-N (<2048) and small-K (<256) 4D weights must be rejected consistently with preswizzle
    be_small_n = _make_backend("ivcore30", hidden=1024, intermediate=512, experts=2)
    w13_sn = torch.zeros((2, 2, 1024, 256), dtype=torch.int8)
    w13_sn_s = torch.ones((2, 1, 1024), dtype=torch.float32)
    w2_sn = torch.zeros((2, 2, 512, 256), dtype=torch.int8)
    w2_sn_s = torch.ones((2, 1, 1024), dtype=torch.float32)
    with pytest.raises(ValueError, match="expected weight"):
        be_small_n.validate_weights(
            MoEWeights(be_small_n.weight_spec, w13_sn, w13_sn_s, w2_sn, w2_sn_s)
        )


def test_w4a8_nn_weight_kn_and_roundtrip_cpu():
    w3d = torch.randint(-128, 128, (2, 256, 1024), dtype=torch.int8)
    assert w4a8_nn_weight_kn(w3d) == (256, 2048)
    w4d = w3d.view(2, 256, 4, 256).permute(0, 2, 1, 3).contiguous()
    assert w4a8_nn_weight_kn(w4d) == (256, 2048)
    assert torch.equal(unswizzle_w4a8_4d(w4d), w3d)


@requires_cuda
def test_preswizzle_gating_rules_and_in_place_replacement(monkeypatch):
    # Default-off: without VLLM_ILU_MOE_W4A8_PANEL4D=1, ivcore30 stays 3D.
    monkeypatch.delenv("VLLM_ILU_MOE_W4A8_PANEL4D", raising=False)
    be30 = _make_backend("ivcore30", hidden=6144, intermediate=2048, experts=2)
    layer, weights_3d = _make_layer_and_weights(be30, device="cuda")
    w13_3d_ref = weights_3d.w13_weight.clone()
    w2_3d_ref = weights_3d.w2_weight.clone()

    unchanged = be30.prepare_runtime_weights(layer, weights_3d)
    assert unchanged is weights_3d
    assert layer.w13_weight.ndim == 3 and layer.w2_weight.ndim == 3

    # Opt-in VLLM_ILU_MOE_W4A8_PANEL4D=1: eligible ivcore30 shape -> 4D in-place.
    monkeypatch.setenv("VLLM_ILU_MOE_W4A8_PANEL4D", "1")
    prepared = be30.prepare_runtime_weights(layer, weights_3d)
    assert tuple(prepared.w13_weight.shape) == (2, 8, 6144, 256)
    assert tuple(prepared.w2_weight.shape) == (2, 12, 2048, 256)
    assert prepared.w13_weight is layer.w13_weight
    assert prepared.w2_weight is layer.w2_weight
    assert isinstance(layer.w13_weight, torch.nn.Parameter)
    assert isinstance(layer.w2_weight, torch.nn.Parameter)
    be30.validate_weights(prepared)
    assert torch.equal(unswizzle_w4a8_4d(prepared.w13_weight), w13_3d_ref)
    assert torch.equal(unswizzle_w4a8_4d(prepared.w2_weight), w2_3d_ref)

    # LL decode helper keeps w13 as 4D and unswizzles w2 back to 3D for fused combine
    assert be30.ixmm_nn_support_error(prepared) is None
    ll_weights = be30.prepare_ixmm_nn_weights(prepared)
    assert tuple(ll_weights.w13_weight.shape) == (2, 8, 6144, 256)
    assert tuple(ll_weights.w2_weight.shape) == (2, 2048, 3072)
    assert torch.equal(ll_weights.w2_weight, w2_3d_ref)

    # Reloading 4D layer.w2_weight in-place must refresh the unswizzled 3D LL copy.
    from types import SimpleNamespace

    from vllm_iluvatar.model_executor.layers.fused_moe import ilu_ixmm_ll_decode

    new_w2_3d = w2_3d_ref.bitwise_not()
    layer.w2_weight.copy_(maybe_preswizzle_w4a8_4d(new_w2_3d, arch="ivcore30"))
    fake_state = SimpleNamespace(compute=be30, weights=ll_weights, v4_packed=False)
    layer._ilu_ixmm_ll_state = fake_state
    orig_get_state = ilu_ixmm_ll_decode.get_layer_state
    monkeypatch.setattr(
        ilu_ixmm_ll_decode,
        "get_layer_state",
        lambda m: getattr(m, "_ilu_ixmm_ll_state", None),
    )
    ilu_ixmm_ll_decode.refresh_model_decode_scales(layer)
    monkeypatch.setattr(ilu_ixmm_ll_decode, "get_layer_state", orig_get_state)
    assert torch.equal(ll_weights.w2_weight, new_w2_3d)

    # ivcore11 stays 3D (preserves ixinfer_w4a8 batched fallback)
    be11 = _make_backend("ivcore11", hidden=6144, intermediate=2048, experts=2)
    layer11, weights11 = _make_layer_and_weights(be11, device="cuda")
    prepared11 = be11.prepare_runtime_weights(layer11, weights11)
    assert prepared11.w13_weight.ndim == 3 and prepared11.w2_weight.ndim == 3

    # N < 2048 (1536, 1024, 512) or non-512-multiple (2304) stay 3D
    for k, n in ((256, 512), (256, 1024), (256, 1536), (256, 2304), (128, 2048)):
        w = torch.zeros((2, k, n // 2), dtype=torch.int8, device="cuda")
        assert maybe_preswizzle_w4a8_4d(w, arch="ivcore30") is w


@requires_corex30
def test_ixmm_backend_4d_standard_and_batched_exact_parity(monkeypatch):
    monkeypatch.setenv("VLLM_ILU_MOE_W4A8_PANEL4D", "1")
    be = _make_backend("ivcore30", hidden=6144, intermediate=2048, experts=4)
    layer, weights_3d = _make_layer_and_weights(be, device="cuda", seed=19)
    weights_3d_copy = MoEWeights(
        weights_3d.spec,
        weights_3d.w13_weight.clone(),
        weights_3d.w13_weight_scale.clone(),
        weights_3d.w2_weight.clone(),
        weights_3d.w2_weight_scale.clone(),
    )
    weights_4d = be.prepare_runtime_weights(layer, weights_3d)
    assert weights_4d.w13_weight.ndim == 4 and weights_4d.w2_weight.ndim == 4

    # 1. Standard path parity
    rng = torch.Generator(device="cpu").manual_seed(23)
    x = torch.randn((16, 6144), generator=rng, dtype=torch.bfloat16).cuda()
    topk_ids = torch.randint(0, 4, (16, 2), generator=rng, dtype=torch.int32).cuda()
    topk_weights = torch.softmax(
        torch.randn((16, 2), generator=rng, dtype=torch.float32), dim=-1
    ).cuda()
    ws = be.workspace_spec(topk_ids.numel(), torch.bfloat16, batched=False).allocate(
        x.device
    )
    out_3d = be.run_standard(
        x, weights_3d_copy, topk_weights, topk_ids, None, workspace=ws
    )
    out_4d = be.run_standard(x, weights_4d, topk_weights, topk_ids, None, workspace=ws)
    assert torch.equal(out_4d, out_3d)

    # 2. Batched path parity
    cap = 8
    xb = torch.randn((4, cap, 6144), generator=rng, dtype=torch.bfloat16).cuda()
    counts = torch.tensor([3, 0, 7, 2], dtype=torch.int32, device="cuda")
    ws_b = be.workspace_spec(4 * cap, torch.bfloat16, batched=True).allocate(x.device)
    out_b3 = torch.zeros_like(xb)
    out_b4 = torch.zeros_like(xb)
    be.run_batched(xb, weights_3d_copy, None, counts, output=out_b3, workspace=ws_b)
    be.run_batched(xb, weights_4d, None, counts, output=out_b4, workspace=ws_b)
    for e, c in enumerate(counts.tolist()):
        if c > 0:
            assert torch.equal(out_b4[e, :c], out_b3[e, :c])


@requires_corex30
def test_nn_moe_method_and_batched_experts_4d_exact_parity(monkeypatch):
    monkeypatch.setenv("VLLM_ILU_MOE_W4A8_PANEL4D", "1")
    experts, hidden, inter = 4, 6144, 2048
    wq = QuantizationArgs(
        num_bits=4,
        type=QuantizationType.INT,
        strategy=QuantizationStrategy.CHANNEL,
        symmetric=True,
        dynamic=False,
    )
    iq = QuantizationArgs(
        num_bits=8,
        type=QuantizationType.INT,
        strategy=QuantizationStrategy.TOKEN,
        symmetric=True,
        dynamic=True,
    )
    parallel = FusedMoEParallelConfig(
        tp_size=1,
        tp_rank=0,
        dp_size=1,
        dp_rank=0,
        ep_size=1,
        ep_rank=0,
        pcp_size=1,
        pcp_rank=0,
        sp_size=1,
        use_ep=False,
        all2all_backend="naive",
        enable_eplb=False,
    )
    moe_cfg = FusedMoEConfig(
        num_experts=experts,
        experts_per_token=2,
        hidden_dim=hidden,
        intermediate_size=inter,
        intermediate_size_per_partition=inter,
        num_local_experts=experts,
        num_logical_experts=experts,
        moe_parallel_config=parallel,
        in_dtype=torch.bfloat16,
        device="cuda",
        activation=MoEActivation.SILU,
        routing_method=None,
    )
    method = IluW4A8NNMoEMethod(
        wq, iq, moe_cfg, ilu_params={"gemm_format": "NN", "pack_version": 1}
    )
    layer = torch.nn.Module()
    layer.moe_config = moe_cfg
    layer.global_num_experts = experts
    layer.local_num_experts = experts
    layer.top_k = 2
    layer.expert_map = None
    layer.activation = MoEActivation.SILU
    layer.swiglu_limit = None
    with torch.device("cuda"):
        method.create_weights(layer, experts, hidden, inter, torch.bfloat16)

    rng = torch.Generator(device="cpu").manual_seed(41)
    w13_3d = torch.randint(
        -128, 128, (experts, hidden, inter), generator=rng, dtype=torch.int8
    ).cuda()
    w2_3d = torch.randint(
        -128, 128, (experts, inter, hidden // 2), generator=rng, dtype=torch.int8
    ).cuda()
    w13_s = (
        torch.rand((experts, 1, 2 * inter), generator=rng, dtype=torch.float32) * 0.05
        + 0.01
    ).cuda()
    w2_s = (
        torch.rand((experts, 1, hidden), generator=rng, dtype=torch.float32) * 0.05
        + 0.01
    ).cuda()
    layer.w13_weight.data.copy_(w13_3d)
    layer.w2_weight.data.copy_(w2_3d)
    layer.w13_weight_scale.data.copy_(w13_s)
    layer.w2_weight_scale.data.copy_(w2_s)

    method.process_weights_after_loading(layer)
    assert tuple(layer.w13_weight.shape) == (experts, 8, hidden, 256)
    assert tuple(layer.w2_weight.shape) == (experts, 12, inter, 256)

    # Batched experts path with 4D vs 3D weights
    qcfg = method.get_fused_moe_quant_config(layer)
    batched = IluMoEBatchedExpertsW4A8NN(
        moe_config=moe_cfg,
        quant_config=qcfg,
        gemm1_info=method.gemm1_info,
        gemm2_info=method.gemm2_info,
        max_num_tokens=4,
        num_dispatchers=1,
    )
    cap = 4
    xb = torch.randn((experts, cap, hidden), generator=rng, dtype=torch.bfloat16).cuda()
    counts = torch.tensor([2, 0, 4, 1], dtype=torch.int32, device="cuda")
    meta = ExpertTokensMetadata(expert_num_tokens=counts, expert_num_tokens_cpu=None)
    out_3d = torch.zeros_like(xb)
    out_4d = torch.zeros_like(xb)
    batched.apply(
        out_3d,
        xb,
        w13_3d,
        w2_3d,
        torch.ones((1, 2), device="cuda"),
        torch.zeros((1, 2), dtype=torch.int32, device="cuda"),
        MoEActivation.SILU,
        experts,
        None,
        None,
        None,
        None,
        None,
        expert_tokens_meta=meta,
    )
    batched.apply(
        out_4d,
        xb,
        layer.w13_weight,
        layer.w2_weight,
        torch.ones((1, 2), device="cuda"),
        torch.zeros((1, 2), dtype=torch.int32, device="cuda"),
        MoEActivation.SILU,
        experts,
        None,
        None,
        None,
        None,
        None,
        expert_tokens_meta=meta,
    )
    for e, c in enumerate(counts.tolist()):
        if c > 0:
            assert torch.equal(out_4d[e, :c], out_3d[e, :c])

    # Verify moe_problem_size() (called by upstream FusedMoEKernel.apply) handles both 3D and 4D weights
    dummy_tk = torch.zeros((4, 2), dtype=torch.int32, device="cuda")
    assert batched.moe_problem_size(xb, w13_3d, w2_3d, dummy_tk) == (
        experts,
        experts * cap,
        2 * inter,
        hidden,
        2,
    )
    assert batched.moe_problem_size(
        xb, layer.w13_weight, layer.w2_weight, dummy_tk
    ) == (
        experts,
        experts * cap,
        2 * inter,
        hidden,
        2,
    )
    std_experts = IluMoEStandardExpertsW4A8NN(
        moe_config=moe_cfg,
        quant_config=qcfg,
        gemm1_info=method.gemm1_info,
        gemm2_info=method.gemm2_info,
    )
    xs = torch.randn((4, hidden), dtype=torch.bfloat16, device="cuda")
    assert std_experts.moe_problem_size(xs, w13_3d, w2_3d, dummy_tk) == (
        experts,
        4,
        2 * inter,
        hidden,
        2,
    )
    assert std_experts.moe_problem_size(
        xs, layer.w13_weight, layer.w2_weight, dummy_tk
    ) == (
        experts,
        4,
        2 * inter,
        hidden,
        2,
    )


def test_preswizzle_inplace_preserves_parameter_identity_and_reloads_via_weight_loader(
    monkeypatch,
):
    from vllm_iluvatar.model_executor.layers.fused_moe.experts import (
        ilu_ixmm_w4a8 as w4a8_mod,
    )

    monkeypatch.setenv("VLLM_ILU_MOE_W4A8_PANEL4D", "1")
    # Run purely on CPU by using a tiny fake-CUDA subclass so this covers CI without GPU.
    experts, k, half_n = 2, 256, 1024  # N = 2048, K = 256 -> 4 panels of 512

    class _FakeCudaInt8(torch.Tensor):
        @property
        def is_cuda(self):
            return True

    def _make_nn_param(fill_val: int) -> torch.nn.Parameter:
        base = torch.full((experts, k, half_n), fill_val, dtype=torch.int8)
        param = torch.nn.Parameter(base.as_subclass(_FakeCudaInt8), requires_grad=False)
        return param

    loader_shapes = []

    def _real_style_3d_loader(param, loaded_weight):
        loader_shapes.append(tuple(param.shape))
        assert param.ndim == 3
        assert tuple(param.shape) == tuple(loaded_weight.shape)
        param.data.copy_(loaded_weight)

    layer = torch.nn.Module()
    p13 = _make_nn_param(1)
    p2 = _make_nn_param(2)
    p13.weight_loader = _real_style_3d_loader
    p13.shard_dim = 2
    p2.weight_loader = _real_style_3d_loader
    p2.shard_dim = 1
    layer.register_parameter("w13_weight", p13)
    layer.register_parameter("w2_weight", p2)

    orig_p13_id, orig_p13_ptr = id(p13), p13.data_ptr()
    orig_p2_id, orig_p2_ptr = id(p2), p2.data_ptr()

    # Round 1: preswizzle 3D -> 4D in place.
    w13_r1, w2_r1 = w4a8_mod.preswizzle_w4a8_nn_layer_weights(layer, arch="ivcore30")
    assert w13_r1 is p13 and id(layer.w13_weight) == orig_p13_id
    assert w2_r1 is p2 and id(layer.w2_weight) == orig_p2_id
    assert layer.w13_weight.data_ptr() == orig_p13_ptr
    assert layer.w2_weight.data_ptr() == orig_p2_ptr
    assert tuple(layer.w13_weight.shape) == (experts, 4, k, 256)
    assert tuple(layer.w2_weight.shape) == (experts, 4, k, 256)
    assert layer.w13_weight.shard_dim == 2
    assert layer.w2_weight.shard_dim == 1

    # Simulate real checkpoint reload via param.weight_loader (expects 3D view).
    rng = torch.Generator(device="cpu").manual_seed(123)
    new_w13_3d = torch.randint(
        -128, 128, (experts, k, half_n), generator=rng, dtype=torch.int8
    )
    new_w2_3d = torch.randint(
        -128, 128, (experts, k, half_n), generator=rng, dtype=torch.int8
    )
    layer.w13_weight.weight_loader(layer.w13_weight, new_w13_3d)
    layer.w2_weight.weight_loader(layer.w2_weight, new_w2_3d)
    assert loader_shapes == [(experts, k, half_n), (experts, k, half_n)]
    assert tuple(layer.w13_weight.shape) == (experts, k, half_n)
    assert tuple(layer.w2_weight.shape) == (experts, k, half_n)

    # Round 2: preswizzle reloaded 3D weights back to 4D in place.
    w13_r2, w2_r2 = w4a8_mod.preswizzle_w4a8_nn_layer_weights(layer, arch="ivcore30")
    assert w13_r2 is p13 and layer.w13_weight.data_ptr() == orig_p13_ptr
    assert w2_r2 is p2 and layer.w2_weight.data_ptr() == orig_p2_ptr
    assert tuple(layer.w13_weight.shape) == (experts, 4, k, 256)
    assert tuple(layer.w2_weight.shape) == (experts, 4, k, 256)
    assert torch.equal(w4a8_mod.unswizzle_w4a8_4d(layer.w13_weight), new_w13_3d)
    assert torch.equal(w4a8_mod.unswizzle_w4a8_4d(layer.w2_weight), new_w2_3d)


def test_preswizzle_partial_single_expert_reload_preserves_untouched_experts(
    monkeypatch,
):
    from vllm_iluvatar.model_executor.layers.fused_moe.experts import (
        ilu_ixmm_w4a8 as w4a8_mod,
    )

    monkeypatch.setenv("VLLM_ILU_MOE_W4A8_PANEL4D", "1")
    experts, k, half_n = 2, 256, 1024  # N = 2048, K = 256 -> 4 panels of 512

    class _FakeCudaInt8(torch.Tensor):
        @property
        def is_cuda(self):
            return True

    rng = torch.Generator(device="cpu").manual_seed(777)
    init_w13_3d = torch.randint(
        -128, 128, (experts, k, half_n), generator=rng, dtype=torch.int8
    )
    init_w2_3d = torch.randint(
        -128, 128, (experts, k, half_n), generator=rng, dtype=torch.int8
    )

    def _partial_expert_loader(
        param, loaded_weight, *, expert_id: int, shard_slice=None
    ):
        assert param.ndim == 3
        if shard_slice is None:
            param.data[expert_id].copy_(loaded_weight)
        else:
            param.data[expert_id, :, shard_slice].copy_(loaded_weight)

    layer = torch.nn.Module()
    p13 = torch.nn.Parameter(
        init_w13_3d.clone().as_subclass(_FakeCudaInt8), requires_grad=False
    )
    p2 = torch.nn.Parameter(
        init_w2_3d.clone().as_subclass(_FakeCudaInt8), requires_grad=False
    )
    p13.weight_loader = _partial_expert_loader
    p2.weight_loader = _partial_expert_loader
    layer.register_parameter("w13_weight", p13)
    layer.register_parameter("w2_weight", p2)

    ptr13, ptr2 = p13.data_ptr(), p2.data_ptr()

    # Initial preswizzle to 4D.
    w4a8_mod.preswizzle_w4a8_nn_layer_weights(layer, arch="ivcore30")
    assert tuple(layer.w13_weight.shape) == (experts, 4, k, 256)

    # Partial reload: update ONLY expert 1 (two shard halves for w13, full for w2).
    new_e1_gate = torch.randint(
        -128, 128, (k, half_n // 2), generator=rng, dtype=torch.int8
    )
    new_e1_up = torch.randint(
        -128, 128, (k, half_n // 2), generator=rng, dtype=torch.int8
    )
    new_e1_down = torch.randint(-128, 128, (k, half_n), generator=rng, dtype=torch.int8)
    layer.w13_weight.weight_loader(
        layer.w13_weight, new_e1_gate, expert_id=1, shard_slice=slice(0, half_n // 2)
    )
    layer.w13_weight.weight_loader(
        layer.w13_weight,
        new_e1_up,
        expert_id=1,
        shard_slice=slice(half_n // 2, half_n),
    )
    layer.w2_weight.weight_loader(layer.w2_weight, new_e1_down, expert_id=1)

    # Re-swizzle back to 4D in place; untouched expert 0 must remain bit-exact!
    w4a8_mod.preswizzle_w4a8_nn_layer_weights(layer, arch="ivcore30")
    assert layer.w13_weight.data_ptr() == ptr13
    assert layer.w2_weight.data_ptr() == ptr2

    final_w13 = w4a8_mod.unswizzle_w4a8_4d(layer.w13_weight)
    final_w2 = w4a8_mod.unswizzle_w4a8_4d(layer.w2_weight)
    assert torch.equal(final_w13[0], init_w13_3d[0])
    assert torch.equal(final_w13[1, :, : half_n // 2], new_e1_gate)
    assert torch.equal(final_w13[1, :, half_n // 2 :], new_e1_up)
    assert torch.equal(final_w2[0], init_w2_3d[0])
    assert torch.equal(final_w2[1], new_e1_down)


def test_w4a8_nn_process_weights_after_loading_single_projection_reload(monkeypatch):
    """Single-projection partial reload (w2-only, w13-only, or no-op) keeps untouched 4D weights valid."""
    from types import SimpleNamespace

    from vllm_iluvatar.model_executor.layers.fused_moe.experts import (
        ilu_ixmm_w4a8 as w4a8_mod,
    )
    from vllm_iluvatar.model_executor.layers.quantization.backends.w4a8.nn_moe import (
        IluW4A8NNMoEMethod,
    )

    class _FakeCudaInt8(torch.Tensor):
        @property
        def is_cuda(self) -> bool:
            return True

    monkeypatch.setattr(w4a8_mod.ilu_envs, "VLLM_ILU_MOE_W4A8_PANEL4D", True)

    experts, h, inter = 2, 6144, 2048
    rng = torch.Generator().manual_seed(2026)

    def _make_info(k: int, n: int):
        return SimpleNamespace(
            get_pad_weight_shape=lambda: (k, n // 2),
            get_pad_n=lambda: n,
        )

    method = object.__new__(IluW4A8NNMoEMethod)
    method.gemm1_info = _make_info(h, 2 * inter)
    method.gemm2_info = _make_info(inter, h)

    def _expert_loader(param, loaded_weight, *, expert_id: int):
        assert param.ndim == 3
        param.data[expert_id].copy_(loaded_weight)

    init_w13 = torch.randint(
        -128, 128, (experts, h, 2 * inter // 2), generator=rng, dtype=torch.int8
    )
    init_w2 = torch.randint(
        -128, 128, (experts, inter, h // 2), generator=rng, dtype=torch.int8
    )

    layer = torch.nn.Module()
    p13 = torch.nn.Parameter(
        init_w13.clone().as_subclass(_FakeCudaInt8), requires_grad=False
    )
    p2 = torch.nn.Parameter(
        init_w2.clone().as_subclass(_FakeCudaInt8), requires_grad=False
    )
    p13.weight_loader = _expert_loader
    p2.weight_loader = _expert_loader
    layer.register_parameter("w13_weight", p13)
    layer.register_parameter("w2_weight", p2)
    layer.register_parameter(
        "w13_weight_scale",
        torch.nn.Parameter(
            torch.ones((experts, 1, 2 * inter), dtype=torch.float32),
            requires_grad=False,
        ),
    )
    layer.register_parameter(
        "w2_weight_scale",
        torch.nn.Parameter(
            torch.ones((experts, 1, h), dtype=torch.float32),
            requires_grad=False,
        ),
    )

    ptr13, ptr2 = p13.data_ptr(), p2.data_ptr()
    method.process_weights_after_loading(layer)
    assert tuple(layer.w13_weight.shape) == (experts, (2 * inter) // 512, h, 256)
    assert tuple(layer.w2_weight.shape) == (experts, h // 512, inter, 256)

    # 1) No-op re-run when both weights remain 4D.
    method.process_weights_after_loading(layer)
    assert layer.w13_weight.data_ptr() == ptr13
    assert layer.w2_weight.data_ptr() == ptr2

    # 2) Reload ONLY w2 (expert 1); w13 stays 4D untouched.
    new_w2_e1 = torch.randint(
        -128, 128, (inter, h // 2), generator=rng, dtype=torch.int8
    )
    layer.w2_weight.weight_loader(layer.w2_weight, new_w2_e1, expert_id=1)
    assert layer.w13_weight.ndim == 4 and layer.w2_weight.ndim == 3
    method.process_weights_after_loading(layer)
    assert tuple(layer.w13_weight.shape) == (experts, (2 * inter) // 512, h, 256)
    assert tuple(layer.w2_weight.shape) == (experts, h // 512, inter, 256)
    assert layer.w13_weight.data_ptr() == ptr13
    assert layer.w2_weight.data_ptr() == ptr2
    assert torch.equal(w4a8_mod.unswizzle_w4a8_4d(layer.w13_weight.data), init_w13)
    exp_w2 = init_w2.clone()
    exp_w2[1].copy_(new_w2_e1)
    assert torch.equal(w4a8_mod.unswizzle_w4a8_4d(layer.w2_weight.data), exp_w2)

    # 3) Reload ONLY w13 (expert 0); w2 stays 4D untouched.
    new_w13_e0 = torch.randint(
        -128, 128, (h, 2 * inter // 2), generator=rng, dtype=torch.int8
    )
    layer.w13_weight.weight_loader(layer.w13_weight, new_w13_e0, expert_id=0)
    assert layer.w13_weight.ndim == 3 and layer.w2_weight.ndim == 4
    method.process_weights_after_loading(layer)
    assert tuple(layer.w13_weight.shape) == (experts, (2 * inter) // 512, h, 256)
    assert tuple(layer.w2_weight.shape) == (experts, h // 512, inter, 256)
    assert layer.w13_weight.data_ptr() == ptr13
    assert layer.w2_weight.data_ptr() == ptr2
    exp_w13 = init_w13.clone()
    exp_w13[0].copy_(new_w13_e0)
    assert torch.equal(w4a8_mod.unswizzle_w4a8_4d(layer.w13_weight.data), exp_w13)
    assert torch.equal(w4a8_mod.unswizzle_w4a8_4d(layer.w2_weight.data), exp_w2)
