# SPDX-License-Identifier: Apache-2.0
"""NVFP4 routed experts converted to the IxInfer W4A8 contract on ivcore11.

The load-bearing claim is that NVFP4 restated as block-FP8 on a ``[1, 16]``
grid is the *same tensor*, not an approximation: e2m1 magnitudes are exact in
float8_e4m3fn and the two scale levels multiply into one. These tests pin that
restatement, the conversion against the converter's own reference, and the
properties of the shared method that the W4A8 target depends on.
"""

import pytest
import torch

from vllm_iluvatar.model_executor.layers.fused_moe.experts.ilu_compute_backend import (
    MoEWeightSpec,
)
from vllm_iluvatar.model_executor.layers.quantization.conversions.nvfp4_to_w4a8 import (
    _E2M1_MAGNITUDES,
    NVFP4_BLOCK_SHAPE,
    convert_nvfp4_to_w4a8,
    nvfp4_source_as_block_fp8,
)

NN_SPEC = MoEWeightSpec("ixinfer_w4a8_nn_v2", "NN", torch.int8, code_multiplier=18)


def _nvfp4_source(experts, n, k, device="cpu"):
    """Random packed NVFP4 weights with their block and global scales."""
    torch.manual_seed(7)
    weight = torch.randint(
        0, 256, (experts, n, k // 2), dtype=torch.uint8, device=device
    )
    block = (torch.rand(experts, n, k // 16, device=device) * 2 + 0.25).to(
        torch.float8_e4m3fn
    )
    global_scale = torch.rand(experts, device=device) * 0.05 + 0.01
    return weight, block, global_scale


def test_e2m1_magnitudes_are_exact_in_e4m3():
    """The restatement is only lossless because this holds."""
    values = torch.tensor(
        list(_E2M1_MAGNITUDES) + [-v for v in _E2M1_MAGNITUDES], dtype=torch.float32
    )
    assert torch.equal(values, values.to(torch.float8_e4m3fn).float())


def test_restatement_reproduces_the_scaled_source_exactly():
    experts, n, k = 2, 64, 128
    weight, block, _ = _nvfp4_source(experts, n, k)
    values, scale = nvfp4_source_as_block_fp8(weight, block)
    assert values.dtype is torch.float8_e4m3fn
    assert values.shape == (experts, n, k)
    assert scale.shape == (experts, n, k // 16)

    # Independent unpack: low nibble first, sign bit 0x08, magnitude bits 0x07.
    table = torch.tensor(_E2M1_MAGNITUDES, dtype=torch.float64)
    nibbles = torch.stack((weight & 0x0F, weight >> 4), dim=-1).flatten(-2)
    expected = table[(nibbles & 0x07).long()]
    expected = torch.where(nibbles & 0x08 != 0, -expected, expected)
    expected = expected * block.float().double().repeat_interleave(16, -1)
    restated = values.float().double() * scale.double().repeat_interleave(16, -1)
    assert torch.equal(restated, expected)


@pytest.mark.parametrize("experts,n,k", [(2, 64, 128), (1, 256, 512)])
def test_conversion_matches_the_converter_reference(experts, n, k):
    from ixformer.inference.backend_registry import registry

    from vllm_iluvatar.ilu_util.arch import cuda_arch

    if cuda_arch() != "ivcore11":
        pytest.skip("NVFP4 experts convert to IxInfer W4A8 on ivcore11")
    weight, block, global_scale = _nvfp4_source(experts, n, k, device="cuda")
    weight_shape, scale_shape = NN_SPEC.shapes(experts, n, k)
    out_weight = torch.empty(weight_shape, dtype=torch.int8, device="cuda")
    out_scale = torch.empty(scale_shape, dtype=torch.float32, device="cuda")
    convert_nvfp4_to_w4a8(
        weight, block, global_scale, out_weight, out_scale, weight_format="ixinfer_nn"
    )

    values, scale = nvfp4_source_as_block_fp8(weight, block)
    ref = registry.get_reference_impl("fp8_block_to_w4a8")
    expected = torch.empty_like(out_weight)
    expected_scale = torch.empty_like(out_scale)
    for e in range(experts):
        ref(
            values[e],
            scale[e],
            expected[e],
            expected_scale[e],
            block_shape=NVFP4_BLOCK_SHAPE,
            weight_format="ixinfer_nn",
        )
    expected_scale = expected_scale * global_scale.reshape(-1, 1, 1)
    assert torch.equal(out_weight, expected)
    torch.testing.assert_close(out_scale, expected_scale, rtol=1e-6, atol=0)


def test_int4_codes_do_not_depend_on_the_global_scale():
    """Why the global is applied to the channel scale instead of folded in.

    It is a uniform factor, so it cancels in the per-channel ``amax / 127``
    normalization; keeping it out of the block scale means no FP32 rounding
    can reach the codes.
    """
    from vllm_iluvatar.ilu_util.arch import cuda_arch

    if cuda_arch() != "ivcore11":
        pytest.skip("requires the ivcore11 native converter")
    experts, n, k = 2, 64, 128
    weight, block, global_scale = _nvfp4_source(experts, n, k, device="cuda")
    weight_shape, scale_shape = NN_SPEC.shapes(experts, n, k)
    codes = []
    scales = []
    for factor in (1.0, 1e-4):
        out_weight = torch.empty(weight_shape, dtype=torch.int8, device="cuda")
        out_scale = torch.empty(scale_shape, dtype=torch.float32, device="cuda")
        convert_nvfp4_to_w4a8(
            weight,
            block,
            global_scale * factor,
            out_weight,
            out_scale,
            weight_format="ixinfer_nn",
        )
        codes.append(out_weight)
        scales.append(out_scale)
    assert torch.equal(codes[0], codes[1])
    torch.testing.assert_close(scales[0] * 1e-4, scales[1], rtol=1e-6, atol=0)


def test_whole_w13_conversion_equals_converting_the_halves():
    """The NN packing tiles N by 32, so a gate/up split cannot straddle a tile.

    The method converts ``[2I, K]`` in one call rather than per shard; this is
    what makes that safe.
    """
    from vllm_iluvatar.ilu_util.arch import cuda_arch

    if cuda_arch() != "ivcore11":
        pytest.skip("requires the ivcore11 native converter")
    experts, half, k = 1, 96, 128
    n = 2 * half
    weight, block, global_scale = _nvfp4_source(experts, n, k, device="cuda")
    weight_shape, scale_shape = NN_SPEC.shapes(experts, n, k)
    whole = torch.empty(weight_shape, dtype=torch.int8, device="cuda")
    whole_scale = torch.empty(scale_shape, dtype=torch.float32, device="cuda")
    convert_nvfp4_to_w4a8(
        weight, block, global_scale, whole, whole_scale, weight_format="ixinfer_nn"
    )

    split = torch.empty_like(whole)
    split_scale = torch.empty_like(whole_scale)
    for offset in (0, half):
        part_shape, part_scale_shape = NN_SPEC.shapes(experts, half, k)
        part = torch.empty(part_shape, dtype=torch.int8, device="cuda")
        part_scale = torch.empty(part_scale_shape, dtype=torch.float32, device="cuda")
        convert_nvfp4_to_w4a8(
            weight[:, offset : offset + half],
            block[:, offset : offset + half],
            global_scale,
            part,
            part_scale,
            weight_format="ixinfer_nn",
        )
        split[..., offset // 2 : offset // 2 + half // 2] = part
        split_scale[..., offset : offset + half] = part_scale
    assert torch.equal(whole, split)
    torch.testing.assert_close(whole_scale, split_scale, rtol=0, atol=0)


def test_class_name_still_selects_the_modelopt_loading_protocol():
    """``ilu_routed_experts.weight_loader`` dispatches NVFP4 on the class name.

    It checks ``"ModelOpt" in self.quant_method.__class__.__name__`` to pick
    the NVFP4 scale protocol. Renaming this class without that substring sends
    the block ``w13_weight_scale`` into the generic per-scale branch, which
    raises "quant method must be one of ..." because community's
    ``create_weights`` attaches no ``quant_method`` attribute to it.
    """
    from vllm_iluvatar.model_executor.layers.quantization.backends.fp4.nvfp4_moe import (
        IluModelOptNvFp4MoEMethod,
    )

    assert "ModelOpt" in IluModelOptNvFp4MoEMethod.__name__


def test_k_alignment_follows_the_conversion_target(default_vllm_config):
    """Source K stays on the checkpoint group; ix30 pads to 256 after load."""
    from vllm_iluvatar.ilu_util.arch import cuda_arch
    from vllm_iluvatar.model_executor.layers.quantization.backends.fp4.nvfp4_moe import (
        IluModelOptNvFp4MoEMethod,
    )

    method = object.__new__(IluModelOptNvFp4MoEMethod)
    method.selection = None
    assert method.k_alignment == (16 if cuda_arch() == "ivcore30" else 32)


def test_nvfp4_ixmm_pads_unaligned_intermediate():
    from vllm_iluvatar.model_executor.layers.fused_moe.experts.ilu_compute_backend import (
        MoEComputeConfig,
        get_moe_backend,
        select_moe_backend,
    )
    from vllm_iluvatar.model_executor.layers.quantization.backends.fp4.nvfp4_moe import (
        IluModelOptNvFp4MoEMethod,
    )
    from vllm_iluvatar.model_executor.layers.quantization.common.moe_compute_binding import (
        pad_ixmm_fp4fp8_config,
    )

    config = MoEComputeConfig(6144, 384, 2, 2)
    padded = pad_ixmm_fp4fp8_config(config)
    # MiniMax TP8: w13 N=768 is already 256-aligned. Only w2 K needs 384 -> 512.
    assert padded.intermediate == 384
    assert padded.w2_k == 512
    assert 2 * padded.intermediate == 768
    assert padded.w13_k == 6144
    assert padded.w2_n == 6144
    assert pad_ixmm_fp4fp8_config(MoEComputeConfig(256, 256, 2, 2)).intermediate == 256
    hidden_pad = pad_ixmm_fp4fp8_config(MoEComputeConfig(608, 288, 2, 2))
    assert (hidden_pad.hidden, hidden_pad.w13_k, hidden_pad.w2_n) == (608, 768, 768)
    assert (hidden_pad.intermediate, hidden_pad.w2_k) == (384, 512)
    # 224 is 16-aligned so NVFP4 create_weights can load it; fused N=448 still pads to 256.
    unaligned_n = pad_ixmm_fp4fp8_config(MoEComputeConfig(624, 224, 2, 2, limit=7.0))
    assert unaligned_n.hidden == 624
    assert (unaligned_n.w13_k, unaligned_n.w2_n, unaligned_n.intermediate) == (
        768,
        768,
        256,
    )
    selection = select_moe_backend("ivcore30", name="ixmm_fp4fp8", layout="fp4fp8")
    backend = get_moe_backend(selection)
    assert backend.padded_config(config).w2_k == padded.w2_k
    assert backend.support_error(unaligned_n, selection) is None

    # ``_pad_chunk`` writes the converter rectangle: w13 N stays 768, w2 K 192 -> 256 packed.
    w13 = torch.arange(2 * 768 * 8, dtype=torch.uint8).reshape(2, 768, 8)
    assert IluModelOptNvFp4MoEMethod._pad_chunk(w13, 2, 768, 8).shape == (2, 768, 8)
    w2 = torch.ones(2, 6144, 192, dtype=torch.uint8)
    padded_w2 = IluModelOptNvFp4MoEMethod._pad_chunk(w2, 1, 6144, 256)
    assert padded_w2.shape == (2, 6144, 256)
    assert torch.equal(padded_w2[..., :192], w2)
    assert torch.count_nonzero(padded_w2[..., 192:]) == 0
    halves = IluModelOptNvFp4MoEMethod._pad_chunk(
        torch.ones(1, 576, 4, dtype=torch.uint8), 2, 768, 4
    )
    assert halves.shape == (1, 768, 4)
    assert torch.count_nonzero(halves[:, 288:384]) == 0
    assert torch.count_nonzero(halves[:, 672:]) == 0
    # If intermediate later widens, fused w13 N 768 -> 1024 pads each half.
    widened = IluModelOptNvFp4MoEMethod._pad_chunk(
        torch.ones(1, 768, 4, dtype=torch.uint8), 2, 1024, 4
    )
    assert widened.shape == (1, 1024, 4)
    assert torch.equal(widened[:, :384], torch.ones(1, 384, 4, dtype=torch.uint8))
    assert torch.count_nonzero(widened[:, 384:512]) == 0
    assert torch.equal(widened[:, 512:896], torch.ones(1, 384, 4, dtype=torch.uint8))
    assert torch.count_nonzero(widened[:, 896:]) == 0


def test_the_post_conversion_lifecycle_comes_from_the_mixin():
    """Nothing after the conversion may stay NVFP4-specific."""
    from vllm_iluvatar.model_executor.layers.quantization.backends.fp4.nvfp4_moe import (
        IluModelOptNvFp4MoEMethod,
    )
    from vllm_iluvatar.model_executor.layers.quantization.common.moe_compute_binding import (
        MoEComputeBindingMixin,
    )

    for name in (
        "apply",
        "get_fused_moe_quant_config",
        "maybe_make_prepare_finalize",
        "select_gemm_impl",
    ):
        assert getattr(IluModelOptNvFp4MoEMethod, name) is getattr(
            MoEComputeBindingMixin, name
        )


@pytest.mark.parametrize("layout,half,down_k", [("TN", 288, 384), ("NN", 320, 320)])
def test_nvfp4_modelopt_conversion_pads_each_half(layout, half, down_k):
    from types import SimpleNamespace

    from ixformer.inference import functions as ops

    from vllm_iluvatar.ilu_util.arch import cuda_arch
    from vllm_iluvatar.model_executor.layers.fused_moe.experts.ilu_compute_backend import (
        select_moe_backend,
    )
    from vllm_iluvatar.model_executor.layers.quantization.backends.fp4.nvfp4_moe import (
        IluModelOptNvFp4MoEMethod,
    )

    if not torch.cuda.is_available() or cuda_arch() != "ivcore11":
        pytest.skip("BI150 W4A8 required")
    hidden, intermediate, experts = 608, 288, 2
    method = object.__new__(IluModelOptNvFp4MoEMethod)
    method.selection = select_moe_backend(
        "ivcore11", name="ixinfer_w4a8", layout=layout
    )
    method._compute = None
    method.validate_checkpoint = method.stage_on_cpu = False
    method.expert_chunk_size = 1
    layer = torch.nn.Module()
    layer.moe_config = SimpleNamespace(
        hidden_dim=hidden,
        intermediate_size_per_partition=intermediate,
        intermediate_size_per_partition_unpadded=intermediate,
        ep_rank=0,
    )
    layer.local_num_experts = layer.global_num_experts = experts
    layer.activation = "silu"
    layer.apply_router_weight_on_input = False
    result = {}
    for group, n, k in (
        ("w13", 2 * intermediate, hidden),
        ("w2", hidden, intermediate),
    ):
        raw = torch.randint(256, (experts, n, k // 2), device="cuda", dtype=torch.uint8)
        scales = torch.full((experts, n, k // 16), 0.5, device="cuda").to(
            torch.float8_e4m3fn
        )
        globals_ = torch.full(
            (experts, 2) if group == "w13" else (experts,), 0.25, device="cuda"
        )
        for suffix, tensor in (
            ("_weight", raw),
            ("_weight_scale", scales),
            ("_weight_scale_2", globals_),
        ):
            layer.register_parameter(
                group + suffix, torch.nn.Parameter(tensor, requires_grad=False)
            )
        result[group] = nvfp4_source_as_block_fp8(raw, scales)
    method.process_weights_after_loading(layer)
    compute = method._compute
    assert (compute.intermediate, compute.config.w2_k) == (half, down_k)

    for group, (values, scales) in result.items():
        halves = 2 if group == "w13" else 1
        n = 2 * half if group == "w13" else compute.config.w2_n
        k = compute.config.w13_k if group == "w13" else down_k
        packed = getattr(layer, group + "_weight")
        channels = getattr(layer, group + "_weight_scale")
        for e in range(experts):
            expected_values = torch.zeros((n, k), device="cuda", dtype=values.dtype)
            expected_scales = torch.zeros((n, k // 16), device="cuda")
            for dst_v, src_v, dst_s, src_s in zip(
                expected_values.chunk(halves),
                values[e].chunk(halves),
                expected_scales.chunk(halves),
                scales[e].chunk(halves),
                strict=True,
            ):
                dst_v[: src_v.shape[0], : src_v.shape[1]].copy_(src_v)
                dst_s[: src_s.shape[0], : src_s.shape[1]].copy_(src_s)
            expected_packed, expected_channels = (
                torch.empty_like(packed[e]),
                torch.empty_like(channels[e]),
            )
            ops.fp8_block_to_w4a8(
                expected_values,
                expected_scales,
                expected_packed,
                expected_channels,
                block_shape=(1, 16),
                weight_format="ixinfer_" + layout.lower(),
            )
            torch.testing.assert_close(packed[e], expected_packed, rtol=0, atol=0)
            torch.testing.assert_close(
                channels[e], expected_channels * 0.25, rtol=0, atol=0
            )


def test_nvfp4_ixmm_w4a8_pads_like_other_sources():
    from types import SimpleNamespace

    from vllm_iluvatar.model_executor.layers.fused_moe.experts.ilu_compute_backend import (
        MoEComputeConfig,
        MoEComputeSelection,
    )
    from vllm_iluvatar.model_executor.layers.quantization.backends.fp4.nvfp4_moe import (
        IluModelOptNvFp4MoEMethod,
    )
    from vllm_iluvatar.model_executor.layers.quantization.common.moe_compute_binding import (
        pad_ixmm_fp4fp8_k_config,
        pad_online_w4a8_config,
    )

    method = object.__new__(IluModelOptNvFp4MoEMethod)
    method.selection = MoEComputeSelection("ixmm_w4a8", "NN", "ivcore30")
    layer = SimpleNamespace(
        moe_config=SimpleNamespace(
            hidden_dim=256,
            intermediate_size_per_partition=160,
            intermediate_size_per_partition_unpadded=160,
            ep_rank=0,
            ep_size=1,
        ),
        local_num_experts=2,
        global_num_experts=2,
        activation="silu",
        apply_router_weight_on_input=False,
    )
    compute = method._compute_config(layer)
    expected = pad_online_w4a8_config(
        MoEComputeConfig(256, 160, 2, 2), 160, method.selection
    )
    assert compute.intermediate == expected.intermediate == 192
    mxfp4 = pad_ixmm_fp4fp8_k_config(MoEComputeConfig(512, 288, 2, 2))
    assert (mxfp4.intermediate, mxfp4.w2_k, 2 * mxfp4.intermediate) == (288, 512, 576)


def test_nvfp4_ixmm_w4a8_conversion_pads_then_converts(monkeypatch):
    from types import SimpleNamespace

    from vllm_iluvatar.model_executor.layers.fused_moe.experts.ilu_compute_backend import (
        MoEComputeSelection,
    )
    from vllm_iluvatar.model_executor.layers.quantization.backends.fp4 import nvfp4_moe
    from vllm_iluvatar.model_executor.layers.quantization.backends.fp4.nvfp4_moe import (
        IluModelOptNvFp4MoEMethod,
    )

    if not torch.cuda.is_available():
        pytest.skip("NVFP4 conversion writes derived weights on CUDA")
    hidden, intermediate, experts = 256, 160, 2
    method = object.__new__(IluModelOptNvFp4MoEMethod)
    method.selection = MoEComputeSelection("ixmm_w4a8", "NN", "ivcore30")
    method._compute = None
    method.validate_checkpoint = method.stage_on_cpu = False
    method.expert_chunk_size = 1
    layer = torch.nn.Module()
    layer.moe_config = SimpleNamespace(
        hidden_dim=hidden,
        intermediate_size_per_partition=intermediate,
        intermediate_size_per_partition_unpadded=intermediate,
        ep_rank=0,
        ep_size=1,
    )
    layer.local_num_experts = layer.global_num_experts = experts
    layer.activation = "silu"
    layer.apply_router_weight_on_input = False
    for group, n, k in (
        ("w13", 2 * intermediate, hidden),
        ("w2", hidden, intermediate),
    ):
        raw, scales, global_scale = _nvfp4_source(experts, n, k, device="cuda")
        globals_ = (
            global_scale[:, None].expand(experts, 2).contiguous()
            if group == "w13"
            else global_scale
        )
        for suffix, tensor in (
            ("_weight", raw),
            ("_weight_scale", scales),
            ("_weight_scale_2", globals_),
        ):
            layer.register_parameter(
                group + suffix, torch.nn.Parameter(tensor, requires_grad=False)
            )
    seen = {}

    def fake_convert(
        weight, scale, global_scale, out_weight, out_scale, *, weight_format
    ):
        seen[tuple(weight.shape)] = (tuple(scale.shape), weight_format)
        out_weight.zero_()
        out_scale.fill_(1)

    monkeypatch.setattr(nvfp4_moe, "convert_nvfp4_to_w4a8", fake_convert)
    monkeypatch.setattr(
        IluModelOptNvFp4MoEMethod, "_bind_compute", lambda self, layer: None
    )
    method.process_weights_after_loading(layer)
    compute = method._compute_config(layer)
    assert compute.intermediate == 192
    # Chunk size 1: converter sees one expert of the padded rectangle.
    assert (1, 2 * compute.intermediate, compute.w13_k // 2) in seen
    assert (1, compute.w2_n, compute.w2_k // 2) in seen
    assert seen[(1, 2 * compute.intermediate, compute.w13_k // 2)][1] == "ixmm_nn"
    spec = method._target_spec()
    assert (
        tuple(layer.w13_weight.shape)
        == spec.shapes(experts, 2 * compute.intermediate, compute.w13_k)[0]
    )
    assert (
        tuple(layer.w2_weight.shape)
        == spec.shapes(experts, compute.w2_n, compute.w2_k)[0]
    )


def test_nvfp4_ixmm_fp4fp8_conversion_pads_288_then_converts(monkeypatch):
    """288 is 16-aligned; ix30 pad raises w13 N 576→768 and w2 K 288→512."""
    from types import SimpleNamespace

    from vllm_iluvatar.model_executor.layers.fused_moe.experts.ilu_compute_backend import (
        MoEComputeSelection,
    )
    from vllm_iluvatar.model_executor.layers.quantization.backends.fp4 import nvfp4_moe
    from vllm_iluvatar.model_executor.layers.quantization.backends.fp4.nvfp4_moe import (
        IluModelOptNvFp4MoEMethod,
    )

    if not torch.cuda.is_available():
        pytest.skip("NVFP4 conversion writes derived weights on CUDA")
    hidden, intermediate, experts = 256, 288, 2
    method = object.__new__(IluModelOptNvFp4MoEMethod)
    method.selection = MoEComputeSelection("ixmm_fp4fp8", "fp4fp8", "ivcore30")
    method._compute = None
    method.validate_checkpoint = method.stage_on_cpu = False
    method.expert_chunk_size = 1
    layer = torch.nn.Module()
    layer.moe_config = SimpleNamespace(
        hidden_dim=hidden,
        intermediate_size_per_partition=intermediate,
        intermediate_size_per_partition_unpadded=intermediate,
        ep_rank=0,
        ep_size=1,
    )
    layer.local_num_experts = layer.global_num_experts = experts
    layer.activation = "silu"
    layer.apply_router_weight_on_input = False
    for group, n, k in (
        ("w13", 2 * intermediate, hidden),
        ("w2", hidden, intermediate),
    ):
        raw, scales, global_scale = _nvfp4_source(experts, n, k, device="cuda")
        globals_ = (
            global_scale[:, None].expand(experts, 2).contiguous()
            if group == "w13"
            else global_scale
        )
        for suffix, tensor in (
            ("_weight", raw),
            ("_weight_scale", scales),
            ("_weight_scale_2", globals_),
        ):
            layer.register_parameter(
                group + suffix, torch.nn.Parameter(tensor, requires_grad=False)
            )
    seen = []

    def fake_convert(weight, scale, global_scale):
        seen.append(tuple(weight.shape))
        experts_n, n, packed_k = weight.shape
        k = packed_k * 2
        return (
            torch.zeros(experts_n, k // 2, n, dtype=torch.uint8, device=weight.device),
            torch.ones(experts_n, k // 256, n, device=weight.device),
        )

    monkeypatch.setattr(nvfp4_moe, "preprocess_nvfp4_weight_for_ixmm", fake_convert)
    monkeypatch.setattr(
        IluModelOptNvFp4MoEMethod, "_bind_compute", lambda self, layer: None
    )
    method.process_weights_after_loading(layer)
    compute = method._compute_config(layer)
    assert compute.intermediate == 384
    assert compute.w2_k == 512
    assert 2 * compute.intermediate == 768
    # Converter sees the padded rectangle, one expert per chunk.
    assert (1, 768, 128) in seen
    assert (1, 256, 256) in seen
    spec = method._target_spec()
    assert tuple(layer.w13_weight.shape) == spec.shapes(experts, 768, 256)[0]
    assert tuple(layer.w2_weight.shape) == spec.shapes(experts, 256, 512)[0]


@pytest.mark.parametrize("activation", ["silu", "swigluoai_uninterleave"])
def test_ixmm_fp4fp8_run_paths_pad_and_crop(monkeypatch, activation):
    from vllm_iluvatar.model_executor.layers.fused_moe.experts import ilu_ixmm_fp4fp8
    from vllm_iluvatar.model_executor.layers.fused_moe.experts.ilu_compute_backend import (
        MoEComputeConfig,
        MoEWeights,
        select_moe_backend,
    )
    from vllm_iluvatar.model_executor.layers.quantization.common.moe_compute_binding import (
        pad_ixmm_fp4fp8_config,
    )

    config = pad_ixmm_fp4fp8_config(
        MoEComputeConfig(608, 384, 2, 2, activation=activation, limit=7.0)
    )
    backend = ilu_ixmm_fp4fp8.IxMMFP4FP8Backend(
        config, select_moe_backend("ivcore30", name="ixmm_fp4fp8", layout="fp4fp8")
    )
    rows, hidden, experts = 4, 608, 2
    weights = MoEWeights(
        backend.weight_spec,
        torch.zeros(
            experts, config.w13_k // 2, 2 * config.intermediate, dtype=torch.uint8
        ),
        torch.ones(experts, config.w13_k // 256, 2 * config.intermediate),
        torch.zeros(experts, config.w2_k // 2, config.w2_n, dtype=torch.uint8),
        torch.ones(experts, config.w2_k // 256, config.w2_n),
    )
    seen = {}

    def expand(x, order, topk):
        q = torch.zeros(rows, hidden, dtype=torch.float8_e4m3fn)
        return q, torch.ones(rows)

    def gemm(weights, x, scale, prefix, layout, output=None, mode=None):
        seen[prefix] = (tuple(x.shape), tuple(output.shape))
        if prefix == "w2":
            cols = output.shape[-1]
            output.copy_(
                torch.arange(cols, dtype=output.dtype).expand(output.shape[0], cols)
            )
        else:
            output.zero_()
        return output

    def activate(intermediate, order, fp8_output=None):
        seen["fp8_output"] = fp8_output
        q = torch.zeros(rows, config.intermediate, dtype=torch.float8_e4m3fn)
        return q, torch.ones(rows)

    monkeypatch.setattr(
        ilu_ixmm_fp4fp8.ops,
        "moe_compute_token_index_ep_group_layout",
        lambda *a, **k: (
            torch.arange(rows),
            torch.arange(rows),
            torch.zeros(experts, 3, dtype=torch.int32),
        ),
    )
    monkeypatch.setattr(
        ilu_ixmm_fp4fp8.ops, "moe_expand_input_dynamic_scaled_fp8", expand
    )
    monkeypatch.setattr(backend, "gemm", gemm)
    monkeypatch.setattr(backend, "_activation_quant", activate)
    monkeypatch.setattr(
        ilu_ixmm_fp4fp8.ops,
        "moe_gather_output_reduce_sum",
        lambda out, *a, **k: out,
    )
    x = torch.zeros(2, hidden)
    ids = torch.zeros(2, 2, dtype=torch.int32)
    out = backend.run_standard(
        x,
        weights,
        torch.ones(2, 2),
        ids,
        None,
        workspace=backend.workspace_spec(rows, torch.bfloat16).allocate("cpu"),
    )
    assert seen["w13"] == ((rows, config.w13_k), (rows, 2 * config.intermediate))
    assert seen["w2"][0] == (rows, config.w2_k)
    assert out.shape[-1] == hidden
    expected_crop = torch.arange(config.w2_n, dtype=out.dtype).expand(rows, -1)[
        :, :hidden
    ]
    assert torch.equal(out, expected_crop)
    # silu writes a wider fp8_output; swigluoai keeps the logical width and
    # pads the activation afterwards.
    if activation == "swigluoai_uninterleave":
        assert seen["fp8_output"] is None
    else:
        assert seen["fp8_output"] is not None
        assert tuple(seen["fp8_output"].shape) == (rows, config.w2_k)

    from vllm_iluvatar.model_executor.layers.fused_moe.experts.ilu_compute_backend import (
        ROUTED_PACKED_TAG,
    )

    def _expect_logical_q(q_out, hidden_size):
        assert hidden_size == hidden
        assert tuple(q_out.shape) == (rows, hidden)
        q_out.fill_(1)

    def unpack(
        source,
        hidden_size,
        top_k,
        start_expert_id,
        expert_count,
        *,
        expert_map=None,
        group_layout=None,
        topk_weights_out=None,
        q_out=None,
        scale_out=None,
        **_kwargs,
    ):
        _expect_logical_q(q_out, hidden_size)
        scale_out.fill_(1)
        return (
            torch.ones(2, 2),
            torch.arange(rows),
            torch.arange(rows),
            torch.zeros(experts, 3, dtype=torch.int32),
            q_out,
            scale_out,
        )

    def persistent(pack, order, layout, q_out, scale_out, hidden_size, top_k):
        _expect_logical_q(q_out, hidden_size)
        scale_out.fill_(1)

    def expand_ep(
        hidden_states,
        src_to_expert_row,
        expand_tokens,
        topk,
        output=None,
        output_scale=None,
        input_scale=None,
        packed_scale_offset=None,
    ):
        width = (
            packed_scale_offset
            if packed_scale_offset is not None
            else hidden_states.shape[1]
        )
        assert width == hidden
        assert tuple(output.shape) == (rows, hidden)
        output.fill_(1)
        output_scale.fill_(1)

    orig_gemm = gemm

    def gemm_check_tail(weights, x, scale, prefix, layout, output=None, mode=None):
        if prefix == "w13":
            assert x.shape[-1] == config.w13_k
            assert torch.count_nonzero(x[:, hidden:].float()) == 0
        return orig_gemm(weights, x, scale, prefix, layout, output, mode)

    monkeypatch.setattr(backend, "gemm", gemm_check_tail)
    monkeypatch.setattr(ilu_ixmm_fp4fp8.ops, "moe_ep_unpack_index_expand_fp8", unpack)
    monkeypatch.setattr(
        ilu_ixmm_fp4fp8.ops, "moe_ep_expand_packed_fp8_persistent", persistent
    )
    monkeypatch.setattr(ilu_ixmm_fp4fp8.ops, "moe_expand_input_ep", expand_ep)

    packet = torch.zeros(2, hidden + 16, dtype=torch.int8)
    fp8 = torch.zeros(2, hidden, dtype=torch.float8_e4m3fn)
    scales = torch.ones(2)
    for quantized in (
        (packet, hidden, ROUTED_PACKED_TAG),
        (packet, hidden),
        (fp8, scales),
    ):
        workspace = backend.workspace_spec(rows, torch.bfloat16).allocate("cpu")
        workspace.get("input").fill_(7)
        backend.run_standard(
            x,
            weights,
            torch.ones(2, 2),
            ids,
            None,
            workspace=workspace,
            quantized_input=quantized,
        )
        assert seen["w13"][0] == (rows, config.w13_k)

    monkeypatch.setattr(
        ilu_ixmm_fp4fp8.ops,
        "dynamic_scaled_fp8_quant",
        lambda quant, x, scales: (
            torch.zeros(x.shape[0], x.shape[1], dtype=torch.float8_e4m3fn),
            torch.ones(x.shape[0], 1),
        ),
    )
    monkeypatch.setattr(
        ilu_ixmm_fp4fp8.ops,
        "moe_make_padded_dense_tokens_per_experts_fp8",
        lambda **k: torch.zeros(experts, 2, dtype=torch.int32),
    )
    monkeypatch.setattr(
        ilu_ixmm_fp4fp8.ops,
        "moe_group_gemv_swiglu_quant_fp8",
        lambda **k: (
            torch.zeros(rows, config.intermediate, dtype=torch.float8_e4m3fn),
            torch.ones(rows),
        ),
    )
    batched_out = torch.empty(experts, 2, hidden, dtype=torch.bfloat16)
    backend.run_batched(
        torch.zeros(experts, 2, hidden),
        weights,
        None,
        torch.tensor([2, 2]),
        output=batched_out,
        workspace=backend.workspace_spec(rows, torch.bfloat16, batched=True).allocate(
            "cpu"
        ),
    )
    assert seen["w13"][0][-1] == config.w13_k
    assert seen["w2"][0][-1] == config.w2_k
    assert batched_out.shape[-1] == hidden
    batched_crop = torch.arange(config.w2_n, dtype=batched_out.dtype).expand(
        batched_out.numel() // hidden, -1
    )[:, :hidden]
    assert torch.equal(batched_out.reshape(-1, hidden), batched_crop)


def test_ixmm_fp4fp8_skips_extension_when_hidden_padded(monkeypatch):
    from vllm_iluvatar.model_executor.layers.fused_moe.experts import ilu_ixmm_fp4fp8
    from vllm_iluvatar.model_executor.layers.fused_moe.experts.ilu_compute_backend import (
        MoEComputeConfig,
        select_moe_backend,
    )
    from vllm_iluvatar.model_executor.layers.quantization.common.moe_compute_binding import (
        pad_ixmm_fp4fp8_config,
    )

    class _Extension:
        pass

    monkeypatch.setattr(
        ilu_ixmm_fp4fp8, "get_compute_extension", lambda _name: _Extension()
    )
    config = pad_ixmm_fp4fp8_config(
        MoEComputeConfig(608, 384, 2, 2, activation="silu", limit=7.0)
    )
    backend = ilu_ixmm_fp4fp8.IxMMFP4FP8Backend(
        config, select_moe_backend("ivcore30", name="ixmm_fp4fp8", layout="fp4fp8")
    )
    assert backend._run_extension() is None
    aligned = pad_ixmm_fp4fp8_config(
        MoEComputeConfig(512, 384, 2, 2, activation="silu", limit=7.0)
    )
    aligned_backend = ilu_ixmm_fp4fp8.IxMMFP4FP8Backend(
        aligned, select_moe_backend("ivcore30", name="ixmm_fp4fp8", layout="fp4fp8")
    )
    assert isinstance(aligned_backend._run_extension(), _Extension)
