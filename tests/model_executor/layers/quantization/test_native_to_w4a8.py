# SPDX-License-Identifier: Apache-2.0
import pytest
import torch

from vllm_iluvatar.model_executor.layers.quantization.backends.native.moe import (
    _copy_into_param,
    _pack_weight,
)


def _unpack_ixinfer(packed: torch.Tensor, layout: str) -> torch.Tensor:
    """Inverse of IxInfer v2 TN/NN packed INT4 layout -> signed int8 ``[N, K]``."""
    raw = packed.to(torch.uint8).to(torch.int16)
    rows, half_cols = raw.shape
    cols = half_cols * 2
    b = raw.reshape(rows, cols // 32, 16)
    lo = b & 15
    lo = torch.where(lo >= 8, lo - 16, lo)
    hi = (b >> 4) & 15
    hi = torch.where(hi >= 8, hi - 16, hi)
    codes = torch.cat((lo, hi), dim=-1).reshape(rows, cols).to(torch.int8)
    if layout == "NN":
        k, n = rows, cols
        codes = (
            codes.reshape(k // 32, 2, 16, n // 32, 2, 16)
            .permute(0, 4, 2, 3, 1, 5)
            .reshape(k, n)
            .T.contiguous()
        )
    elif layout != "TN":
        raise ValueError(f"Unsupported layout: {layout}")
    return codes


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
@pytest.mark.parametrize("layout", ["NN", "TN"])
@pytest.mark.parametrize("quant_method", ["legacy", "humming", "mse"])
def test_tp_down_projection_preserves_full_k_channel_scale(dtype, layout, quant_method):
    # Rank 0 sees only a small value. Recomputing its scale locally would
    # quantize it to a full-scale code, while a full-K scale rounds it to 0.
    weight = torch.ones(32, 64, dtype=dtype)
    weight[:, 32:] = 127
    weight[0].zero_()

    first, first_scale = _pack_weight(
        weight, layout, k_start=0, k_size=32, quant_method=quant_method
    )
    second, second_scale = _pack_weight(
        weight, layout, k_start=32, k_size=32, quant_method=quant_method
    )
    full, full_scale = _pack_weight(weight, layout, quant_method=quant_method)
    assert torch.count_nonzero(first).item() == 0
    assert torch.count_nonzero(second).item() > 0
    if quant_method == "legacy":
        assert torch.equal(first_scale, torch.ones_like(first_scale))
    else:
        # Row 0 is all-zero -> scale=1.0; positive-dominant rows flip scale < 0.
        assert first_scale[0, 0].item() == 1.0
        assert (first_scale[0, 1:] < 0).all()
    assert torch.equal(first_scale, second_scale)
    assert torch.equal(first_scale, full_scale)
    assert torch.equal(torch.cat((first, second), dim=0 if layout == "NN" else 1), full)


@pytest.mark.parametrize("layout", ["NN", "TN"])
@pytest.mark.parametrize("quant_method", ["legacy", "humming", "mse"])
def test_gate_up_shards_pack_into_fused_weight(layout, quant_method):
    gate = torch.arange(32 * 64, dtype=torch.float16).reshape(32, 64) % 13
    up = -(gate + 3)
    gate_pack, gate_scale = _pack_weight(gate, layout, quant_method=quant_method)
    up_pack, up_scale = _pack_weight(up, layout, quant_method=quant_method)
    packed, scale = _pack_weight(
        torch.cat((gate, up)), layout, quant_method=quant_method
    )
    assert torch.equal(torch.cat((gate_scale, up_scale), dim=1), scale)
    axis = 1 if layout == "NN" else 0
    assert torch.equal(torch.cat((gate_pack, up_pack), dim=axis), packed)


@pytest.mark.parametrize("layout,half,down_k", [("TN", 296, 384), ("NN", 320, 320)])
@pytest.mark.parametrize("quant_method", ["legacy", "humming", "mse"])
def test_native_loader_pads_logical_tp_shards(layout, half, down_k, quant_method):
    from types import SimpleNamespace

    from tests.mxfp4_reference import pack_ixinfer
    from vllm_iluvatar.model_executor.layers.fused_moe.experts.ilu_compute_backend import (
        MoEWeights,
        make_moe_compute,
        select_moe_backend,
    )
    from vllm_iluvatar.model_executor.layers.quantization.backends.native.moe import (
        IluNativeToW4A8MoEMethod,
    )

    hidden, intermediate = 603, 289
    config = SimpleNamespace(
        has_bias=False,
        is_act_and_mul=True,
        intermediate_size_per_partition=intermediate,
        intermediate_size_per_partition_unpadded=intermediate,
        hidden_dim=hidden,
        moe_parallel_config=SimpleNamespace(tp_size=2),
        tp_rank=0,
        ep_rank=0,
    )
    layer = torch.nn.Module()
    layer.moe_config = config
    layer.local_num_experts = layer.global_num_experts = 1
    layer.activation = "silu"
    layer.apply_router_weight_on_input = False
    layer._map_global_expert_id_to_local_expert_id = lambda index: index
    selection = select_moe_backend("ivcore11", name="ixinfer_w4a8", layout=layout)
    method = IluNativeToW4A8MoEMethod(config, selection, quant_method=quant_method)
    method.create_weights(layer, 1, hidden, intermediate, torch.bfloat16)
    compute = make_moe_compute(method._compute_config(layer), selection)
    assert compute.intermediate == half
    assert compute.config.w2_k == down_k

    gate = torch.ones(2 * intermediate, hidden, dtype=torch.bfloat16)
    up = -gate
    down = torch.ones(hidden, 2 * intermediate, dtype=torch.bfloat16)
    down[:, intermediate:] = 127  # Full checkpoint K controls the local codes.
    for name, shard, value in (
        ("w13", "w1", gate),
        ("w13", "w3", up),
        ("w2", "w2", down),
    ):
        weight = getattr(layer, name + "_weight")
        assert weight.weight_loader(weight, value, name, shard, 0, True)

    if quant_method == "legacy":
        codes = torch.zeros(2 * half, compute.config.w13_k, dtype=torch.int8)
        codes[:intermediate, :hidden] = 7
        codes[half : half + intermediate, :hidden] = -7
        assert torch.equal(layer.w13_weight[0], pack_ixinfer(codes, layout))
        assert torch.equal(
            layer.w2_weight_scale, torch.ones_like(layer.w2_weight_scale)
        )
    else:
        w13_codes = _unpack_ixinfer(layer.w13_weight[0], layout)
        # Padded rows/columns stay zero-coded with unit scale.
        assert torch.count_nonzero(w13_codes[intermediate:half]).item() == 0
        assert torch.count_nonzero(w13_codes[half + intermediate :]).item() == 0
        assert torch.count_nonzero(w13_codes[:, hidden:]).item() == 0
        assert torch.equal(
            layer.w13_weight_scale[0, 0, intermediate:half],
            torch.ones(half - intermediate),
        )
        assert torch.equal(
            layer.w13_weight_scale[0, 0, half + intermediate :],
            torch.ones(half - intermediate),
        )
        # Active positive/negative gate/up rows reconstruct constant +/-1 accurately.
        w13_deq = w13_codes.float() * (18.0 * layer.w13_weight_scale[0].T)
        torch.testing.assert_close(
            w13_deq[:intermediate, :hidden],
            torch.ones(intermediate, hidden),
            rtol=1e-4,
            atol=1e-4,
        )
        torch.testing.assert_close(
            w13_deq[half : half + intermediate, :hidden],
            -torch.ones(intermediate, hidden),
            rtol=1e-4,
            atol=1e-4,
        )
        assert (layer.w2_weight_scale[0, 0, :hidden] < 0).all()
        assert torch.equal(
            layer.w2_weight_scale[0, 0, hidden:],
            torch.ones(compute.config.w2_n - hidden),
        )
    assert torch.count_nonzero(layer.w2_weight) == 0
    compute.validate_weights(MoEWeights.from_layer(layer, compute.weight_spec))


def _native_finalize_layer():
    from types import SimpleNamespace

    from vllm_iluvatar.model_executor.layers.fused_moe.experts.ilu_compute_backend import (
        select_moe_backend,
    )
    from vllm_iluvatar.model_executor.layers.quantization.backends.native.moe import (
        IluNativeToW4A8MoEMethod,
    )

    hidden = intermediate = 256
    config = SimpleNamespace(
        has_bias=False,
        is_act_and_mul=True,
        intermediate_size_per_partition=intermediate,
        intermediate_size_per_partition_unpadded=intermediate,
        hidden_dim=hidden,
        moe_parallel_config=SimpleNamespace(tp_size=1),
        tp_rank=0,
        ep_rank=0,
    )
    layer = torch.nn.Module()
    layer.moe_config = config
    layer.layer_name = "experts"
    layer.local_num_experts = layer.global_num_experts = 2
    layer.activation = "silu"
    layer.apply_router_weight_on_input = False
    selection = select_moe_backend("ivcore11", name="ixinfer_w4a8", layout="NN")
    method = IluNativeToW4A8MoEMethod(config, selection)
    method.create_weights(layer, 2, hidden, intermediate, torch.bfloat16)
    return layer, method


def test_native_finalize_rejects_missing_shards_on_real_load():
    layer, method = _native_finalize_layer()
    with pytest.raises(ValueError, match="loaded 0 of 6"):
        method.process_weights_after_loading(layer)


def test_native_dummy_finalize_skips_shard_check(monkeypatch):
    from vllm_iluvatar.model_executor.layers.quantization.common import weight_utils

    monkeypatch.setattr(weight_utils, "is_dummy_load", lambda: True)
    layer, method = _native_finalize_layer()
    method.process_weights_after_loading(layer)
    assert method._compute is not None


@pytest.mark.parametrize("layout", ["NN", "TN"])
def test_humming_signed_peak_maps_larger_tail_to_neg8(layout):
    weight = torch.zeros(32, 64, dtype=torch.bfloat16)
    # Row 0: positive tail dominates (+16 vs -2) -> scale < 0, +16 maps to -8.
    weight[0, 0] = 16.0
    weight[0, 1] = -2.0
    # Row 1: negative tail dominates (-16 vs +2) -> scale > 0, -16 maps to -8.
    weight[1, 0] = -16.0
    weight[1, 1] = 2.0
    # Row 2: smaller/7 (7.0/7=1.0) exceeds larger/8 (7.5/8=0.9375) -> step=1.0.
    weight[2, 0] = 7.5
    weight[2, 1] = -7.0
    # Row 3: all-zero row -> scale=1.0, codes=0.
    # Row 4: non-finite row -> scale must remain non-finite (never masked to 1.0).
    weight[4, 0] = float("nan")
    weight[5, 0] = float("inf")

    packed, scale = _pack_weight(weight, layout, quant_method="humming")
    codes = _unpack_ixinfer(packed, layout)
    dequant = codes.float() * (18.0 * scale.T.float())

    assert scale[0, 0].item() == pytest.approx(-2.0 / 18.0, rel=1e-6)
    assert codes[0, 0].item() == -8
    assert codes[0, 1].item() == 1
    assert dequant[0, 0].item() == pytest.approx(16.0, rel=1e-5)
    assert dequant[0, 1].item() == pytest.approx(-2.0, rel=1e-5)

    assert scale[0, 1].item() == pytest.approx(2.0 / 18.0, rel=1e-6)
    assert codes[1, 0].item() == -8
    assert codes[1, 1].item() == 1
    assert dequant[1, 0].item() == pytest.approx(-16.0, rel=1e-5)
    assert dequant[1, 1].item() == pytest.approx(2.0, rel=1e-5)

    assert scale[0, 2].item() == pytest.approx(-1.0 / 18.0, rel=1e-6)
    assert codes[2, 1].item() == 7
    assert dequant[2, 1].item() == pytest.approx(-7.0, rel=1e-5)

    assert scale[0, 3].item() == 1.0
    assert torch.count_nonzero(codes[3]).item() == 0

    assert torch.isnan(scale[0, 4]).item()
    assert torch.isinf(scale[0, 5]).item()

    # Non-finite rows must also remain non-finite under mse without poisoning
    # finite rows.
    mse_packed, mse_scale = _pack_weight(weight, layout, quant_method="mse")
    mse_codes = _unpack_ixinfer(mse_packed, layout)
    assert torch.isnan(mse_scale[0, 4]).item()
    assert torch.isinf(mse_scale[0, 5]).item()
    assert mse_scale[0, 3].item() == 1.0
    assert torch.count_nonzero(mse_codes[3]).item() == 0
    assert torch.isfinite(mse_scale[0, :4]).all().item()


@pytest.mark.parametrize("layout", ["NN", "TN"])
def test_mse_chunked_search_matches_unchunked_with_ties(monkeypatch, layout):
    from vllm_iluvatar.model_executor.layers.quantization.backends.native import (
        moe as native_moe,
    )

    gen = torch.Generator().manual_seed(99)
    weight = (torch.randn(32, 128, generator=gen) * 0.1).to(torch.bfloat16)
    weight[:16, 0] = 1.5
    weight[16:30, 0] = -1.5
    # Row 30: exact constant row where multiple grid candidates tie at zero error.
    weight[30].fill_(4.0)
    # Row 31: all-zero row.
    weight[31].zero_()

    ref_packed, ref_scale = _pack_weight(weight, layout, quant_method="mse")
    for forced_chunk in (1, 7):
        monkeypatch.setattr(
            native_moe, "_MSE_GRID_CHUNK_ELEMS", weight.numel() * forced_chunk
        )
        packed, scale = _pack_weight(weight, layout, quant_method="mse")
        assert torch.equal(packed, ref_packed)
        assert torch.equal(scale, ref_scale)


@pytest.mark.parametrize("layout", ["NN", "TN"])
def test_mse_lowers_outlier_l2_error_vs_legacy_and_humming(layout):
    gen = torch.Generator().manual_seed(2026)
    weight = (torch.randn(64, 512, generator=gen) * 0.05).to(torch.bfloat16)
    # Inject heavy-tailed outliers in both signs (like Qwen4 gate_up_proj).
    weight[:32, 0] = 0.75
    weight[32:63, 0] = -0.80
    weight[63].zero_()

    errs = {}
    scales = {}
    codes_map = {}
    for method in ("legacy", "humming", "mse"):
        packed, scale = _pack_weight(weight, layout, quant_method=method)
        codes = _unpack_ixinfer(packed, layout)
        dequant = codes.float() * (18.0 * scale.T.float())
        errs[method] = (dequant[:63] - weight[:63].float()).square().mean().item()
        scales[method] = scale
        codes_map[method] = codes

    assert errs["mse"] < errs["humming"] * 0.70
    assert errs["mse"] < errs["legacy"] * 0.65
    # Zero row keeps scale=1.0 and zero codes.
    assert scales["mse"][0, 63].item() == 1.0
    assert torch.count_nonzero(codes_map["mse"][63]).item() == 0
    # Signed-peak convention flips sign on positive-dominant rows.
    assert (scales["mse"][0, :32] < 0).all()
    assert (scales["mse"][0, 32:63] > 0).all()


def test_native_method_rejects_unsupported_quant_method():
    from types import SimpleNamespace

    from vllm_iluvatar.model_executor.layers.fused_moe.experts.ilu_compute_backend import (
        select_moe_backend,
    )
    from vllm_iluvatar.model_executor.layers.quantization.backends.native.moe import (
        IluNativeToW4A8MoEMethod,
    )

    moe = SimpleNamespace()
    nn_sel = select_moe_backend("ivcore11", name="ixinfer_w4a8", layout="NN")
    with pytest.raises(ValueError, match="is not supported"):
        IluNativeToW4A8MoEMethod(moe, nn_sel, quant_method="mse_rescaled")
    with pytest.raises(ValueError, match="Unsupported"):
        IluNativeToW4A8MoEMethod(moe, nn_sel, quant_method="unknown")

    ixmm_sel = select_moe_backend("ivcore11", name="ixmm_w4a8", layout="NN")
    with pytest.raises(ValueError, match="requires one of"):
        IluNativeToW4A8MoEMethod(moe, ixmm_sel, quant_method="mse")


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("layout", ["NN", "TN"])
def test_mse_cuda_work_device_matches_cpu_and_ixformer_reference(layout):
    import inspect

    gen = torch.Generator().manual_seed(77)
    # Build FP8-exact values so native BF16 and ixformer fp8_block_to_w4a8
    # quantize the exact same tensor.
    fp8 = (torch.randn(128, 256, generator=gen) * 2.0).to(torch.float8_e4m3fn)
    weight = fp8.to(torch.bfloat16)
    weight[:64, 0] = 24.0
    weight[64:127, 0] = -24.0
    weight[127].zero_()

    cpu_packed, cpu_scale = _pack_weight(weight, layout, quant_method="mse")
    gpu_packed, gpu_scale = _pack_weight(
        weight, layout, quant_method="mse", work_device=torch.device("cuda")
    )
    assert gpu_packed.is_cuda and gpu_scale.is_cuda
    torch.testing.assert_close(gpu_scale.cpu(), cpu_scale, rtol=1e-4, atol=1e-5)
    w_f32 = weight.float()
    cpu_deq = _unpack_ixinfer(cpu_packed, layout).float() * (18.0 * cpu_scale.T)
    gpu_deq = _unpack_ixinfer(gpu_packed.cpu(), layout).float() * (
        18.0 * gpu_scale.cpu().T
    )
    # Compare per-row L2 MSE so a 1-ULP FP32 reduction tie cannot flake on a
    # single half-way rounding flip.
    cpu_row_mse = (cpu_deq - w_f32).square().mean(dim=-1)
    gpu_row_mse = (gpu_deq - w_f32).square().mean(dim=-1)
    assert (gpu_row_mse <= cpu_row_mse * (1.0 + 1e-4) + 1e-10).all()
    assert (cpu_row_mse <= gpu_row_mse * (1.0 + 1e-4) + 1e-10).all()

    # Cross-check against ixformer's fp8_block_to_w4a8 reference when supported.
    try:
        import ixformer.inference.functions as ops
    except ImportError:
        return
    if (
        not hasattr(ops, "fp8_block_to_w4a8")
        or "quant_method" not in inspect.signature(ops.fp8_block_to_w4a8).parameters
    ):
        return
    fp8_exact = weight.to(torch.float8_e4m3fn)
    bf16_exact = fp8_exact.to(torch.bfloat16)
    bf16_f32 = bf16_exact.float()
    ones_scale = torch.ones((1, 2), dtype=torch.float32, device="cuda")
    w_fmt = "ixinfer_nn" if layout == "NN" else "ixinfer_tn"
    for method in ("humming", "mse"):
        nat_p, nat_s = _pack_weight(
            bf16_exact,
            layout,
            quant_method=method,
            work_device=torch.device("cuda") if method == "mse" else None,
        )
        ixf_p = torch.empty_like(nat_p, device="cuda")
        ixf_s = torch.empty_like(nat_s, device="cuda")
        ops.fp8_block_to_w4a8(
            fp8_exact.cuda(),
            ones_scale,
            ixf_p,
            ixf_s,
            block_shape=(128, 128),
            weight_format=w_fmt,
            quant_method=method,
            backend="torch",
        )
        nat_deq = _unpack_ixinfer(nat_p.cpu(), layout).float() * (
            18.0 * nat_s.cpu().T.float()
        )
        ixf_deq = _unpack_ixinfer(ixf_p.cpu(), layout).float() * (
            18.0 * ixf_s.cpu().T.float()
        )
        torch.testing.assert_close(nat_s.cpu(), ixf_s.cpu(), rtol=1e-4, atol=1e-5)
        nat_row_mse = (nat_deq - bf16_f32).square().mean(dim=-1)
        ixf_row_mse = (ixf_deq - bf16_f32).square().mean(dim=-1)
        assert (nat_row_mse <= ixf_row_mse * (1.0 + 1e-4) + 1e-10).all()
        assert (ixf_row_mse <= nat_row_mse * (1.0 + 1e-4) + 1e-10).all()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("layout", ["NN", "TN"])
@pytest.mark.parametrize("quant_method", ["humming", "mse"])
def test_native_w4a8_signed_scale_and_neg8_gpu_gemm_contract(layout, quant_method):
    from types import SimpleNamespace

    import ixformer.inference.functions as ops

    from vllm_iluvatar.ilu_util.arch import is_ivcore11
    from vllm_iluvatar.model_executor.layers.fused_moe.experts.ilu_compute_backend import (
        select_moe_backend,
    )
    from vllm_iluvatar.model_executor.layers.quantization.backends.native.moe import (
        IluNativeToW4A8MoEMethod,
    )

    if not is_ivcore11():
        pytest.skip("Native IxInfer W4A8 kernels are ivcore11-only")

    cpu_gen = torch.Generator().manual_seed(123)
    cuda_gen = torch.Generator(device="cuda").manual_seed(123)
    num_experts, hidden, intermediate = 2, 256, 256
    config = SimpleNamespace(
        has_bias=False,
        is_act_and_mul=True,
        intermediate_size_per_partition=intermediate,
        intermediate_size_per_partition_unpadded=intermediate,
        hidden_dim=hidden,
        moe_parallel_config=SimpleNamespace(tp_size=1),
        tp_rank=0,
        ep_rank=0,
    )
    layer = torch.nn.Module()
    layer.moe_config = config
    layer.layer_name = "experts"
    layer.local_num_experts = layer.global_num_experts = num_experts
    layer.activation = "silu"
    layer.apply_router_weight_on_input = False
    layer._map_global_expert_id_to_local_expert_id = lambda idx: idx
    selection = select_moe_backend("ivcore11", name="ixinfer_w4a8", layout=layout)
    method = IluNativeToW4A8MoEMethod(config, selection, quant_method=quant_method)
    with torch.device("cuda"):
        method.create_weights(layer, num_experts, hidden, intermediate, torch.bfloat16)

    for e in range(num_experts):
        w1 = (torch.randn(intermediate, hidden, generator=cpu_gen) * 0.2).to(
            torch.bfloat16
        )
        w3 = (torch.randn(intermediate, hidden, generator=cpu_gen) * 0.2).to(
            torch.bfloat16
        )
        w2 = (torch.randn(hidden, intermediate, generator=cpu_gen) * 0.2).to(
            torch.bfloat16
        )
        # Force both positive-dominant (negative scale, code=-8) and negative-dominant
        # (positive scale, code=-8) channels into the loaded weights.
        w1[: intermediate // 2, 0] = 4.0
        w1[intermediate // 2 :, 0] = -4.0
        w3[: intermediate // 2, 0] = 3.5
        w3[intermediate // 2 :, 0] = -3.5
        for group, shard, tensor in (
            ("w13", "w1", w1),
            ("w13", "w3", w3),
            ("w2", "w2", w2),
        ):
            param = getattr(layer, f"{group}_weight")
            assert param.weight_loader(param, tensor, group, shard, e, True)
    method.process_weights_after_loading(layer)

    # Confirm signed scales and -8 codes are actually exercised in runtime weights.
    w13_codes = torch.stack(
        [_unpack_ixinfer(layer.w13_weight[e].cpu(), layout) for e in range(num_experts)]
    ).cuda()
    assert (w13_codes == -8).any().item()
    assert (layer.w13_weight_scale < 0).any().item()
    assert (layer.w13_weight_scale > 0).any().item()

    x = torch.randn(
        (32, hidden), device="cuda", dtype=torch.bfloat16, generator=cuda_gen
    )
    a, sa = ops.scaled_int8_quant(x)
    out = torch.empty((32, 2 * intermediate), device="cuda", dtype=torch.bfloat16)
    ops.moe_w4a8_group_gemm(
        a,
        layer.w13_weight,
        sa,
        layer.w13_weight_scale,
        torch.bfloat16,
        torch.tensor([16, 16], dtype=torch.int32),
        format=layout,
        version=2,
        group_size=-1,
        output=out,
        backend="ixinfer",
    )
    expected = torch.empty_like(out)
    for e, (start, end) in enumerate(((0, 16), (16, 32))):
        expected[start:end] = (
            (a[start:end].float() @ w13_codes[e].float().T)
            * sa.reshape(-1, 1)[start:end]
            * layer.w13_weight_scale[e]
            * 18.0
        ).to(torch.bfloat16)
    torch.testing.assert_close(out, expected, rtol=0.016, atol=0.016)

    # Also validate the Decode GEMV kernel (moe_w4a8_group_gemv) on both NN/TN.
    x_dec = torch.randn(
        (4, hidden), device="cuda", dtype=torch.bfloat16, generator=cuda_gen
    )
    topk_ids = torch.tensor([[0], [0], [1], [1]], device="cuda", dtype=torch.int32)
    inverse, order, counts_gpu, _, _, dense_gpu = ops.moe_compute_token_index_ep(
        topk_ids=topk_ids,
        num_experts=num_experts,
        start_expert_id=0,
        end_expert_id=num_experts,
        graph_safe=True,
        return_dense_expert_sizes=True,
    )
    q_dec, sa_dec = ops.moe_expand_input_dynamic_scaled_int8(
        hidden_states=x_dec,
        dst_to_src=order,
        dst_tokens=4,
        topk=1,
        src_to_dst=inverse,
        output_format=1,
        check_valid=True,
    )
    out_gemv = torch.empty((4, 2 * intermediate), device="cuda", dtype=torch.bfloat16)
    method._compute.gemm(
        method._runtime_weights,
        q_dec,
        sa_dec,
        "w13",
        counts_gpu,
        torch.bfloat16,
        decode=True,
        order=order,
        dense=dense_gpu,
        output=out_gemv,
    )
    # Reference using format=0 output of the same quantizer so activation
    # quantization and expert-sorted row order match q_dec exactly.
    a_dec, sa_ref = ops.moe_expand_input_dynamic_scaled_int8(
        hidden_states=x_dec,
        dst_to_src=order,
        dst_tokens=4,
        topk=1,
        src_to_dst=inverse,
        output_format=0,
        check_valid=True,
    )
    expected_dec = torch.empty_like(out_gemv)
    for e, (start, end) in enumerate(((0, 2), (2, 4))):
        expected_dec[start:end] = (
            (a_dec[start:end].float() @ w13_codes[e].float().T)
            * sa_ref.reshape(-1, 1)[start:end]
            * layer.w13_weight_scale[e]
            * 18.0
        ).to(torch.bfloat16)
    torch.testing.assert_close(out_gemv, expected_dec, rtol=0.016, atol=0.016)

    if layout == "NN":
        from ixformer.inference.ixmm_backend import ixmm_available

        if ixmm_available():
            out_ixmm = torch.empty_like(out)
            ops.moe_w4a8_group_gemm_ixmm(
                a,
                layer.w13_weight,
                sa.reshape(-1),
                layer.w13_weight_scale.flatten(1),
                torch.tensor([[0, 16], [16, 32]], device="cuda", dtype=torch.int32),
                out_ixmm,
                alpha=18.0,
                backend="ixmm",
            )
            torch.testing.assert_close(out_ixmm, expected, rtol=0.016, atol=0.016)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize(
    "shape,k_size,expect_gpu_out",
    [
        # Qwen4 Decode w2 (4 MiB FP32 input, 512 KiB int8 output <= 1 MiB small pool)
        ((2048, 512), 256, True),
        # Larger expert shard (> 1 MiB int8 output stages final q4/scale on CPU)
        ((2048, 1024), 1024, False),
    ],
)
def test_mse_cuda_work_device_uses_zero_large_pool_segments(
    shape, k_size, expect_gpu_out
):
    """Row-tiled CUDA MSE must allocate zero large-pool segments (>1 MiB).

    Upstream vLLM's ``load_model()`` scopes ``max_split_size_mb=20``, which
    prevents splitting/reusing 20 MiB large-pool segments; keeping all device
    scratch inside the <= 1 MiB small pool prevents unbounded segment growth.
    """
    dev = torch.device("cuda")
    gen = torch.Generator().manual_seed(11)
    weight = torch.randn(shape, dtype=torch.bfloat16, generator=gen)
    torch.cuda.synchronize(dev)
    torch.cuda.empty_cache()
    stats_before = torch.cuda.memory_stats(dev)
    alloc_before = stats_before["allocation.large_pool.allocated"]
    seg_before = stats_before["segment.large_pool.allocated"]
    for _ in range(8):
        packed, scale = _pack_weight(
            weight, "NN", 0, k_size, quant_method="mse", work_device=dev
        )
        assert packed.is_cuda is expect_gpu_out
        assert scale.is_cuda is expect_gpu_out
    torch.cuda.synchronize(dev)
    stats_after = torch.cuda.memory_stats(dev)
    assert stats_after["allocation.large_pool.allocated"] == alloc_before
    assert stats_after["segment.large_pool.allocated"] == seg_before


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_copy_into_param_noncontiguous_large_nn_uses_zero_large_pool():
    """Chunked CPU->non-contiguous CUDA copy must stay inside the small pool."""
    dev = torch.device("cuda")
    full = torch.zeros((2048, 2048), dtype=torch.int8, device=dev)
    target = full.narrow(1, 1024, 1024)
    assert not target.is_contiguous()
    gen = torch.Generator().manual_seed(13)
    src = torch.randint(-128, 127, (2048, 1024), dtype=torch.int8, generator=gen)
    torch.cuda.synchronize(dev)
    torch.cuda.empty_cache()
    stats_before = torch.cuda.memory_stats(dev)
    alloc_before = stats_before["allocation.large_pool.allocated"]
    seg_before = stats_before["segment.large_pool.allocated"]
    _copy_into_param(target, src)
    torch.cuda.synchronize(dev)
    stats_after = torch.cuda.memory_stats(dev)
    assert stats_after["allocation.large_pool.allocated"] == alloc_before
    assert stats_after["segment.large_pool.allocated"] == seg_before
    assert torch.equal(target.cpu(), src)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize(
    "shape,k_start,k_size,padded_shape,expect_gpu_out",
    [
        # 2 tiles (512 + 88), non-zero k_start, padded_shape, <= 1 MiB GPU output
        ((600, 512), 128, 256, (640, 256), True),
        # 5 tiles (128*4 + 88), padded_shape, > 1 MiB CPU-staged output
        ((600, 2048), 0, 2048, (640, 2048), False),
    ],
)
def test_mse_cuda_multitile_parity_and_non_finite(
    shape, k_start, k_size, padded_shape, expect_gpu_out
):
    """Multi-tile CUDA MSE matches CPU across tail tiles, padding, and NaN/Inf."""
    gen = torch.Generator().manual_seed(77)
    dev = torch.device("cuda")
    n, _k = shape
    padded_n, padded_k = padded_shape
    weight = (torch.randn(shape, generator=gen) * 0.25).to(torch.bfloat16)
    weight[3, 0] = float("nan")
    weight[7, 1] = float("inf")
    weight[9].zero_()
    weight[n - 5, 0] = float("nan")
    weight[n - 3, 1] = float("-inf")
    weight[n - 1].zero_()

    cpu_p, cpu_s = _pack_weight(
        weight,
        "NN",
        k_start,
        k_size,
        padded_shape=padded_shape,
        quant_method="mse",
        work_device=None,
    )
    gpu_p, gpu_s = _pack_weight(
        weight,
        "NN",
        k_start,
        k_size,
        padded_shape=padded_shape,
        quant_method="mse",
        work_device=dev,
    )
    assert gpu_p.is_cuda is expect_gpu_out
    assert gpu_s.is_cuda is expect_gpu_out

    cpu_codes = _unpack_ixinfer(cpu_p, "NN")
    gpu_codes = _unpack_ixinfer(gpu_p.cpu(), "NN")
    cpu_scale = cpu_s.squeeze(0)
    gpu_scale = gpu_s.cpu().squeeze(0)

    # Non-finite rows in both first and tail tiles must keep NaN/+Inf scales and 0 codes.
    for row in (3, n - 5):
        assert torch.isnan(gpu_scale[row])
        assert (gpu_codes[row] == 0).all()
    for row in (7, n - 3):
        assert torch.isinf(gpu_scale[row]) and gpu_scale[row] > 0
        assert (gpu_codes[row] == 0).all()
    for row in (9, n - 1):
        assert gpu_scale[row].item() == 1.0
        assert (gpu_codes[row] == 0).all()

    # Padded rows must have scale == 1.0 and zero codes.
    assert (gpu_scale[n:padded_n] == 1.0).all()
    assert (gpu_codes[n:padded_n] == 0).all()
    assert gpu_codes.shape == (padded_n, padded_k)

    # Finite active rows must match CPU scale and L2-MSE across all tiles.
    finite_mask = torch.ones(n, dtype=torch.bool)
    finite_mask[[3, 7, 9, n - 5, n - 3, n - 1]] = False
    torch.testing.assert_close(
        gpu_scale[:n][finite_mask],
        cpu_scale[:n][finite_mask],
        rtol=1e-4,
        atol=1e-5,
    )
    w_local = weight.narrow(1, k_start, k_size).float()[finite_mask]
    cpu_deq = cpu_codes[:n, :k_size][finite_mask].float() * (
        18.0 * cpu_scale[:n][finite_mask].unsqueeze(1)
    )
    gpu_deq = gpu_codes[:n, :k_size][finite_mask].float() * (
        18.0 * gpu_scale[:n][finite_mask].unsqueeze(1)
    )
    cpu_mse = (cpu_deq - w_local).square().mean(dim=-1)
    gpu_mse = (gpu_deq - w_local).square().mean(dim=-1)
    assert (gpu_mse <= cpu_mse * (1.0 + 1e-4) + 1e-10).all()
    assert (cpu_mse <= gpu_mse * (1.0 + 1e-4) + 1e-10).all()
