# SPDX-License-Identifier: Apache-2.0
"""Check TP gate/up halves and EP expert ranges in the paired FP8 upload slot."""

import pytest
import torch
from safetensors.torch import save_file

from vllm_iluvatar.model_executor.layers.fused_moe.experts.ilu_compute_backend import (
    MoEWeightSpec,
)
from vllm_iluvatar.model_executor.layers.quantization.common.block_fp8_loader import (
    BlockFp8LoadSpec,
    make_block_fp8_loader,
)
from vllm_iluvatar.model_executor.model_loader.ilu_default_loader import (
    PairedLoadSession,
)
from vllm_iluvatar.model_executor.model_loader.ilu_paired_weights import (
    DeferredCheckpointTensor,
    checkpoint_references,
)


def _route(layer, refs, session, total, *, whole):
    for ref in refs:
        name = ref.source.name
        group = name.split(".")[0]
        is_scale = name.endswith("scale")
        param = getattr(layer, group + ("_weight_scale_inv" if is_scale else "_weight"))
        value = DeferredCheckpointTensor(ref, session.readers)
        if whole:
            for expert in range(total):
                if group == "w13":
                    half = value.shape[1] // 2
                    for shard, offset in (("w1", 0), ("w3", half)):
                        param.weight_loader(
                            param,
                            value[expert].narrow(0, offset, half),
                            name,
                            shard,
                            expert,
                        )
                else:
                    param.weight_loader(param, value[expert], name, "w2", expert)
        else:
            _, expert, shard, _ = name.split(".")
            param.weight_loader(param, value, name, shard, int(expert))


def _checkpoint(tmp_path, total, h, m, tp, scale_dtype, whole):
    torch.manual_seed(321)
    source = {}
    for group, n, k in (("w13", 2 * m * tp, h), ("w2", h, m * tp)):
        source[group] = torch.randint(-32, 33, (total, n, k)).to(torch.float8_e4m3fn)
        source[group + "_scale"] = (
            torch.rand((total, (n + 127) // 128, (k + 127) // 128)) + 0.1
        ).to(scale_dtype)
    weights, scales = {}, {}
    for name, value in source.items():
        is_scale = name.endswith("scale")
        group = name.removesuffix("_scale")
        collection = scales if is_scale else weights
        if whole:
            collection[group + "." + ("scale" if is_scale else "weight")] = value
        else:
            for expert in range(total):
                parts = ("w1", "w3") if group == "w13" else ("w2",)
                for shard, part in zip(parts, value[expert].chunk(len(parts), dim=0)):
                    collection[
                        f"{group}.{expert}.{shard}."
                        + ("scale" if is_scale else "weight")
                    ] = part.contiguous()
    files = [str(tmp_path / "scale.safetensors"), str(tmp_path / "weight.safetensors")]
    save_file(scales, files[0])
    save_file(weights, files[1])
    return source, checkpoint_references(files)


@pytest.mark.parametrize(
    "whole,tp,ep,m,dtype",
    [
        (True, 2, 1, 256, torch.bfloat16),
        (False, 2, 1, 256, torch.float32),
        (True, 1, 2, 256, torch.bfloat16),
        (False, 4, 1, 32, torch.float32),
        (True, 2, 1, 192, torch.float32),
    ],
)
def test_source_views_tp_refinement_and_ep(
    tmp_path, monkeypatch, whole, tp, ep, m, dtype
):
    local, h = 2, 256
    total = local * ep
    layer = torch.nn.Module()
    layer._map_global_expert_id_to_local_expert_id = lambda e: (
        e - (ep - 1) * local if (ep - 1) * local <= e < ep * local else -1
    )
    spec = MoEWeightSpec("ixinfer_w4a8_nn_v2", "NN", torch.int8, code_multiplier=18)
    loader = make_block_fp8_loader(
        spec, BlockFp8LoadSpec(local, h, m, (128, 128), tp, tp - 1)
    )
    loader.create_weights(layer, {})
    source, refs = _checkpoint(tmp_path, total, h, m, tp, dtype, whole)
    seen = []
    original_write = loader._write

    def check(group, expert, shard, weight, scale):
        global_e = (ep - 1) * local + expert
        raw = source[group][global_e].float()
        expanded = (
            source[group + "_scale"][global_e]
            .float()
            .repeat_interleave(128, 0)
            .repeat_interleave(128, 1)[: raw.shape[0], : raw.shape[1]]
        )
        expected = raw * expanded
        if group == "w13":
            expected = expected.chunk(2, 0)[int(shard == "w3")].chunk(tp, 0)[-1]
        else:
            expected = expected.chunk(tp, 1)[-1]
        bn, bk = loader._conversion_block
        actual = (
            weight.float()
            * scale.repeat_interleave(bn, 0).repeat_interleave(bk, 1)[
                : weight.shape[0], : weight.shape[1]
            ]
        )
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
        seen.append((expert, shard))
        original_write(group, expert, shard, weight, scale)

    monkeypatch.setattr(loader, "_write", check)
    monkeypatch.setattr(
        loader, "convert_shard", lambda w, s, out, os: (out.zero_(), os.fill_(1))
    )
    session = PairedLoadSession({loader: "experts"})
    session.bind()
    try:
        _route(layer, refs, session, total, whole=whole)
        assert session.readers.reads == 0
        session.finish()
    finally:
        session.close()
    loader.finalize()
    assert set(seen) == set(loader.expected_pairs())
    assert not hasattr(layer, "w13_weight_scale_inv")
    assert layer.w13_weight_scale.dtype == torch.float32
    with pytest.raises(RuntimeError, match="finalized"):
        loader.finalize()


@pytest.mark.parametrize("mode", ["auto", "w4a8"])
@pytest.mark.parametrize("tp,ep,whole", [(2, 1, True), (2, 1, False), (1, 2, True)])
def test_native_load_compute_contract(tmp_path, monkeypatch, mode, tp, ep, whole):
    from ixformer.inference.backend_registry import registry

    from vllm_iluvatar.config.ilu_compute import select_four_bit_expert_compute
    from vllm_iluvatar.ilu_util.arch import cuda_arch
    from vllm_iluvatar.model_executor.layers.fused_moe.experts.ilu_compute_backend import (
        get_moe_backend,
    )
    from vllm_iluvatar.model_executor.layers.quantization.backends.fp4.fp8_moe import (
        preprocess_fp8_block_weight_for_ixmm,
    )

    arch = cuda_arch()
    if arch not in ("ivcore11", "ivcore30"):
        pytest.skip("requires a supported Iluvatar GPU")
    mode = (
        ("ixinfer_w4a8_tn_v2" if arch == "ivcore11" else "ixmm_w4a8_nn")
        if mode == "w4a8"
        else "auto"
    )
    selection = select_four_bit_expert_compute(arch, mode, source="block-FP8")
    spec = get_moe_backend(selection).get_weight_spec(selection.layout)
    local, h, m = 2, 256, 256
    total = local * ep
    layer = torch.nn.Module()
    layer._map_global_expert_id_to_local_expert_id = lambda e: (
        e - (ep - 1) * local if (ep - 1) * local <= e < ep * local else -1
    )
    loader = make_block_fp8_loader(
        spec, BlockFp8LoadSpec(local, h, m, (128, 128), tp, tp - 1)
    )
    with torch.device("cuda"):
        loader.create_weights(layer, {})
    source, refs = _checkpoint(tmp_path, total, h, m, tp, torch.bfloat16, whole)
    session = PairedLoadSession({loader: "experts"})
    session.bind()
    try:
        _route(layer, refs, session, total, whole=whole)
        with torch.device("cuda"):
            session.finish()
    finally:
        session.close()
    weights = loader.finalize()
    for group in ("w13", "w2"):
        src = source[group][(ep - 1) * local : ep * local]
        scales = source[group + "_scale"][(ep - 1) * local : ep * local].float()
        if group == "w13":
            src = torch.cat([x.chunk(tp, 1)[-1] for x in src.chunk(2, 1)], 1)
            scales = torch.cat([x.chunk(tp, 1)[-1] for x in scales.chunk(2, 1)], 1)
        else:
            src = src.chunk(tp, 2)[-1]
            scales = scales.chunk(tp, 2)[-1]
        actual = getattr(weights, group + "_weight")
        actual_scale = getattr(weights, group + "_weight_scale")
        if spec.format_id == "ixmm_fp4fp8":
            expected, es = preprocess_fp8_block_weight_for_ixmm(
                src.cuda(), scales.cuda(), (128, 128)
            )
        else:
            ref = registry.get_reference_impl("fp8_block_to_w4a8")
            expected, es = torch.empty_like(actual), torch.empty_like(actual_scale)
            fmt = (
                "ixmm_nn"
                if spec.format_id == "ixmm_w4a8_nn"
                else "ixinfer_" + spec.layout.lower()
            )
            for e in range(local):
                ref(
                    src[e],
                    scales[e],
                    expected[e],
                    es[e],
                    block_shape=(128, 128),
                    weight_format=fmt,
                )
        assert torch.equal(actual, expected)
        torch.testing.assert_close(actual_scale, es, rtol=1e-6, atol=0)


@pytest.mark.parametrize("fail", [False, True])
def test_direct_parameter_writes_and_upload_cleanup(tmp_path, monkeypatch, fail):
    from vllm_iluvatar.model_executor.layers.quantization.common import (
        block_fp8_loader as module,
    )

    spec = MoEWeightSpec("ixinfer_w4a8_nn_v2", "NN", torch.int8, code_multiplier=18)
    layers, loaders = [], []
    pointers = []

    def converter(weight, scale, output, output_scale, **kwargs):
        pointers.append(
            (
                output.untyped_storage().data_ptr(),
                output_scale.untyped_storage().data_ptr(),
            )
        )
        output.fill_(3)
        output_scale.fill_(2)
        if fail:
            raise RuntimeError("conversion failed")

    monkeypatch.setattr(module, "_native_converter", lambda name: converter)
    for m in (128, 256):
        layer = torch.nn.Module()
        layer._map_global_expert_id_to_local_expert_id = lambda e: e
        loader = make_block_fp8_loader(spec, BlockFp8LoadSpec(1, 256, m, (128, 128)))
        loader.create_weights(layer, {})
        layers.append(layer)
        loaders.append(loader)
    destinations = {
        (
            getattr(layer, group + "_weight").untyped_storage().data_ptr(),
            getattr(layer, group + "_" + loader.scale_parameter_name)
            .untyped_storage()
            .data_ptr(),
        )
        for loader, layer in zip(loaders, layers)
        for group in ("w13", "w2")
    }
    session = PairedLoadSession(dict.fromkeys(loaders, "experts"))
    session.bind()
    try:
        for index, (layer, loader) in enumerate(zip(layers, loaders)):
            directory = tmp_path / str(index)
            directory.mkdir()
            _, refs = _checkpoint(
                directory, 1, 256, loader.load_spec.intermediate, 1, torch.float32, True
            )
            _route(layer, refs, session, 1, whole=True)
        if fail:
            with pytest.raises(RuntimeError, match="conversion failed"):
                session.finish()
        else:
            session.finish()
            assert len(pointers) == 6
            for loader in loaders:
                weights = loader.finalize()
                assert torch.all(weights.w13_weight == 3)
                assert torch.all(weights.w2_weight_scale == 2)
        slot = next(iter(session.buffers.values()))
        assert slot.conversion.numel() == 0
        assert pointers and all(pair in destinations for pair in pointers)
    finally:
        slots = list(session.buffers.values())
        session.close()
    assert all(slot.host is slot.gpu is slot.conversion is None for slot in slots)


@pytest.mark.parametrize("method", ["legacy", "humming", "mse"])
@pytest.mark.parametrize(
    "format_id,layout,mult,expected_fmt",
    [
        ("ixmm_w4a8_nn", "NN", 1, "ixmm_nn"),
        ("ixinfer_w4a8_nn_v2", "NN", 18, "ixinfer_nn"),
        ("ixinfer_w4a8_tn_v2", "TN", 18, "ixinfer_tn"),
        ("ixinfer_w4a8_nn_v1", "NN", 1, "ixinfer_nn_v1"),
    ],
)
def test_block_fp8_loader_passes_quant_method_when_non_legacy(
    monkeypatch, method, format_id, layout, mult, expected_fmt
):
    from unittest.mock import create_autospec

    from vllm_iluvatar.model_executor.layers.quantization.common import (
        block_fp8_loader as module,
    )

    def convert(
        weight,
        scale,
        target,
        target_scale,
        *,
        block_shape,
        weight_format,
        backend,
        quant_method="legacy",
    ):
        pass

    converter = create_autospec(convert)
    monkeypatch.setattr(module, "_native_converter", lambda _: converter)
    spec = MoEWeightSpec(format_id, layout, torch.int8, code_multiplier=mult)
    loader = make_block_fp8_loader(
        spec, BlockFp8LoadSpec(1, 256, 256, (128, 128), quant_method=method)
    )
    loader._conversion_block = (128, 128)
    inputs = tuple(object() for _ in range(4))
    loader.convert_shard(*inputs)
    expected_kwargs = {
        "block_shape": (128, 128),
        "weight_format": expected_fmt,
        "backend": "ixformer_native",
    }
    if method != "legacy":
        expected_kwargs["quant_method"] = method
    converter.assert_called_once_with(*inputs, **expected_kwargs)


@pytest.mark.parametrize("method", ["legacy", "humming", "mse"])
def test_block_fp8_loader_checks_old_converter_before_allocating(monkeypatch, method):
    from unittest.mock import create_autospec

    from vllm_iluvatar.model_executor.layers.quantization.common import (
        block_fp8_loader as module,
    )

    def old_convert(
        weight, scale, target, target_scale, *, block_shape, weight_format, backend
    ):
        pass

    converter = create_autospec(old_convert)
    monkeypatch.setattr(module, "_native_converter", lambda _: converter)
    spec = MoEWeightSpec("ixmm_w4a8_nn", "NN", torch.int8)
    load_spec = BlockFp8LoadSpec(1, 256, 256, (128, 128), quant_method=method)
    if method == "legacy":
        loader = make_block_fp8_loader(spec, load_spec)
        loader._conversion_block = (128, 128)
        inputs = tuple(object() for _ in range(4))
        loader.convert_shard(*inputs)
        converter.assert_called_once_with(
            *inputs,
            block_shape=(128, 128),
            weight_format="ixmm_nn",
            backend="ixformer_native",
        )
    else:
        with pytest.raises(
            RuntimeError, match="upgrade ixformer before loading weights"
        ):
            make_block_fp8_loader(spec, load_spec)
        converter.assert_not_called()


def test_block_fp8_loader_rejects_unsupported_quant_method_and_format():
    fp4_spec = MoEWeightSpec(
        "ixmm_fp4fp8", "fp4fp8", torch.uint8, scale_group_size=256, alignment=32
    )
    with pytest.raises(ValueError, match="quant_method"):
        make_block_fp8_loader(
            fp4_spec, BlockFp8LoadSpec(1, 256, 256, (128, 128), quant_method="mse")
        )
    w4a8_spec = MoEWeightSpec("ixmm_w4a8_nn", "NN", torch.int8)
    with pytest.raises(ValueError, match="not supported"):
        make_block_fp8_loader(
            w4a8_spec,
            BlockFp8LoadSpec(1, 256, 256, (128, 128), quant_method="mse_rescaled"),
        )


_W4A8_MODE_TO_FMT = {
    "ixmm_w4a8_nn": "ixmm_nn",
    "ixinfer_w4a8_nn_v2": "ixinfer_nn",
    "ixinfer_w4a8_tn_v2": "ixinfer_tn",
    "ixinfer_w4a8_nn_v1": "ixinfer_nn_v1",
}


def _unpack_w4a8_expert(packed: torch.Tensor, fmt: str) -> torch.Tensor:
    """Unpack one expert INT4 TN/NN packed tensor to signed [N, K] float32."""
    p = packed.cpu().to(torch.uint8)
    lo = (p & 15).to(torch.int8)
    hi = ((p >> 4) & 15).to(torch.int8)
    lo = torch.where(lo >= 8, lo - 16, lo)
    hi = torch.where(hi >= 8, hi - 16, hi)
    if fmt == "ixinfer_tn":
        n, half_k = p.shape
        return (
            torch.stack(
                (lo.view(n, half_k // 16, 16), hi.view(n, half_k // 16, 16)),
                dim=2,
            )
            .reshape(n, half_k * 2)
            .float()
        )
    k, half_n = p.shape
    n = half_n * 2
    tiles = torch.stack((lo, hi), dim=0).view(2, k // 32, 2, 16, n // 32, 16)
    return tiles.permute(4, 2, 5, 1, 0, 3).reshape(n, k).float()


def _assert_w4a8_conversion_matches(
    actual,
    actual_scale,
    expected,
    expected_scale,
    *,
    fmt,
    method,
    source,
    scales,
    block_shape,
):
    assert actual.dtype == expected.dtype == torch.int8
    assert actual.shape == expected.shape
    assert actual_scale.dtype == expected_scale.dtype == torch.float32
    assert actual_scale.shape == expected_scale.shape
    assert torch.isfinite(actual_scale).all()

    bn, bk = block_shape
    multiplier = 18.0 if fmt in ("ixinfer_tn", "ixinfer_nn") else 1.0
    if method == "humming":
        torch.testing.assert_close(actual_scale, expected_scale, rtol=1e-5, atol=1e-7)

    for expert in range(source.shape[0]):
        n, k = source[expert].shape
        expanded = (
            scales[expert]
            .cpu()
            .double()
            .repeat_interleave(bn, 0)
            .repeat_interleave(bk, 1)[:n, :k]
        )
        values = (source[expert].cpu().double() * expanded).float().double()
        native = _unpack_w4a8_expert(actual[expert], fmt).double()
        ref = _unpack_w4a8_expert(expected[expert], fmt).double()
        native_scale = actual_scale[expert].cpu().double().reshape(-1, 1) * multiplier
        ref_scale = expected_scale[expert].cpu().double().reshape(-1, 1) * multiplier
        if method == "humming":
            # FP32 division and scale serialization can land on either side
            # of a tie. Require exact codes everywhere else.
            mismatched = native != ref
            if mismatched.any():
                assert (ref_scale.expand_as(values)[mismatched] != 0).all()
                normalized = (
                    values[mismatched] / ref_scale.expand_as(values)[mismatched]
                )
                lower = normalized.floor()
                tolerance = (
                    4 * torch.finfo(torch.float32).eps * normalized.abs().clamp_min(1)
                )
                assert ((normalized - lower - 0.5).abs() <= tolerance).all()
                assert ((native[mismatched] - ref[mismatched]).abs() == 1).all()
                assert torch.equal(
                    torch.minimum(native[mismatched], ref[mismatched]), lower
                )
        else:
            err_native = (native * native_scale - values).square().sum(dim=-1)
            err_ref = (ref * ref_scale - values).square().sum(dim=-1)
            # Match the IxFormer MSE quality bound for each reconstructed row.
            assert (err_native <= err_ref * (1.0 + 1e-4) + 1e-10).all()


@pytest.mark.parametrize(
    "mode",
    [
        "ixmm_w4a8_nn",
        "ixinfer_w4a8_nn_v2",
        "ixinfer_w4a8_tn_v2",
        "ixinfer_w4a8_nn_v1",
    ],
)
@pytest.mark.parametrize("method", ["humming", "mse"])
def test_native_load_w4a8_quant_method(tmp_path, mode, method):
    import inspect

    from ixformer.inference import functions as ops
    from ixformer.inference.backend_registry import registry

    from vllm_iluvatar.config.ilu_compute import select_four_bit_expert_compute
    from vllm_iluvatar.ilu_util.arch import cuda_arch
    from vllm_iluvatar.model_executor.layers.fused_moe.experts.ilu_compute_backend import (
        get_moe_backend,
    )

    arch = cuda_arch()
    if arch not in ("ivcore11", "ivcore30") or not torch.cuda.is_available():
        pytest.skip("requires a supported Iluvatar GPU")
    if arch == "ivcore30" and mode != "ixmm_w4a8_nn":
        pytest.skip(f"{mode} is only supported on ivcore11")
    if "quant_method" not in inspect.signature(ops.fp8_block_to_w4a8).parameters:
        pytest.skip("installed ixformer fp8_block_to_w4a8 lacks quant_method")
    assert registry.resolve("fp8_block_to_w4a8", forced="ixformer_native") == (
        "ixformer_native"
    )
    selection = select_four_bit_expert_compute(arch, mode, source="block-FP8")
    spec = get_moe_backend(selection).get_weight_spec(selection.layout)
    # Single expert suffices to verify quant_method parity; multi-expert EP/TP
    # routing is already exercised by test_source_views_tp_refinement_and_ep.
    local, h, m = 1, 256, 256
    layer = torch.nn.Module()
    layer._map_global_expert_id_to_local_expert_id = lambda e: e
    loader = make_block_fp8_loader(
        spec, BlockFp8LoadSpec(local, h, m, (128, 128), quant_method=method)
    )
    with torch.device("cuda"):
        loader.create_weights(layer, {})
    source, refs = _checkpoint(tmp_path, local, h, m, 1, torch.float32, True)
    session = PairedLoadSession({loader: "experts"})
    session.bind()
    try:
        _route(layer, refs, session, local, whole=True)
        with torch.device("cuda"):
            session.finish()
    finally:
        session.close()
    weights = loader.finalize()
    # Loader coverage: shard writes must match one native conversion of the
    # same expert. humming / MSE vs torch live in ixformer.
    fmt = _W4A8_MODE_TO_FMT[spec.format_id]
    for group in ("w13", "w2"):
        src = source[group]
        scales = source[group + "_scale"].float()
        actual = getattr(weights, group + "_weight")
        actual_scale = getattr(weights, group + "_weight_scale")
        expected, es = torch.empty_like(actual), torch.empty_like(actual_scale)
        for e in range(local):
            ops.fp8_block_to_w4a8(
                src[e].cuda(),
                scales[e].cuda(),
                expected[e],
                es[e],
                block_shape=(128, 128),
                weight_format=fmt,
                quant_method=method,
                backend="ixformer_native",
            )
        _assert_w4a8_conversion_matches(
            actual,
            actual_scale,
            expected,
            es,
            fmt=fmt,
            method=method,
            source=src,
            scales=scales,
            block_shape=(128, 128),
        )


def test_fp8_staging_pads_unaligned_runtime_geometry(monkeypatch):
    """608/288 is 32-aligned but not converter-aligned; staging must pad N/K."""
    from vllm_iluvatar.model_executor.layers.fused_moe.experts.ilu_compute_backend import (
        MoEComputeConfig,
        MoEWeightSpec,
    )
    from vllm_iluvatar.model_executor.layers.quantization.common.moe_compute_binding import (
        pad_ixmm_fp4fp8_config,
    )
    from vllm_iluvatar.model_executor.layers.quantization.common.paired_moe_loader import (
        ExpertUploadBuffer,
    )

    hidden, intermediate = 608, 288
    padded = pad_ixmm_fp4fp8_config(MoEComputeConfig(hidden, intermediate, 1, 1))
    spec = MoEWeightSpec(
        "ixmm_fp4fp8", "fp4fp8", torch.uint8, scale_group_size=256, alignment=32
    )
    loader = make_block_fp8_loader(
        spec,
        BlockFp8LoadSpec(
            1,
            hidden,
            intermediate,
            (128, 128),
            runtime_intermediate=padded.intermediate,
            w13_k_padded=padded.w13_k_padded,
            w2_n_padded=padded.w2_n_padded,
            w2_k_padded=padded.w2_k_padded,
        ),
    )
    layer = torch.nn.Module()
    layer._map_global_expert_id_to_local_expert_id = lambda e: e
    loader.create_weights(layer, {})
    loader.bind_upload_buffer(
        ExpertUploadBuffer(loader.staging_bytes, layer.w13_weight.device)
    )
    seen = []

    def capture(weight, scale, target, target_scale):
        seen.append((weight.detach().clone(), scale.detach().clone()))
        target.zero_()
        target_scale.fill_(1)

    monkeypatch.setattr(loader, "convert_shard", capture)

    def load(group, shard, weight, scale):
        loader.load_shard(group, False, weight, shard, 0)
        loader.load_shard(group, True, scale, shard, 0)

    def expected_scale(group, source_scale):
        sliced = loader._slice(source_scale, group, True)
        n, k, bn, bk = loader._runtime_geometry(group)
        expected = torch.ones((n + bn - 1) // bn, (k + bk - 1) // bk)
        expected[: sliced.shape[0], : sliced.shape[1]] = sliced
        return expected

    w13 = torch.full((intermediate, hidden), 2, dtype=torch.float8_e4m3fn)
    w13_scale = torch.full(
        tuple(loader.source_shape("w13", True)),
        0.5,
        dtype=torch.float32,
    )
    load("w13", "w1", w13, w13_scale)
    staged_w, staged_s = seen[-1]
    runtime_n, runtime_k, _, _ = loader._runtime_geometry("w13")
    assert tuple(staged_w.shape) == (runtime_n, runtime_k) == (384, 768)
    assert torch.equal(staged_w[:intermediate, :hidden].float(), w13.float())
    assert torch.count_nonzero(staged_w[intermediate:, :].float()) == 0
    assert torch.count_nonzero(staged_w[:, hidden:].float()) == 0
    assert torch.equal(staged_s, expected_scale("w13", w13_scale))

    w2 = torch.full((hidden, intermediate), 3, dtype=torch.float8_e4m3fn)
    w2_scale = torch.full(
        tuple(loader.source_shape("w2", True)),
        0.25,
        dtype=torch.float32,
    )
    load("w2", "w2", w2, w2_scale)
    staged_w, staged_s = seen[-1]
    runtime_n, runtime_k, _, _ = loader._runtime_geometry("w2")
    assert tuple(staged_w.shape) == (runtime_n, runtime_k) == (768, 512)
    assert torch.equal(staged_w[:hidden, :intermediate].float(), w2.float())
    assert torch.count_nonzero(staged_w[hidden:, :].float()) == 0
    assert torch.count_nonzero(staged_w[:, intermediate:].float()) == 0
    assert torch.equal(staged_s, expected_scale("w2", w2_scale))


def test_dummy_fp8_ixmm_allocates_padded_runtime_shapes(monkeypatch):
    """Dummy FP8 create must allocate the same padded rectangle as a real load."""
    from types import SimpleNamespace

    from vllm_iluvatar.model_executor.layers.fused_moe.experts.ilu_compute_backend import (
        MoEComputeConfig,
        get_moe_backend,
        select_moe_backend,
    )
    from vllm_iluvatar.model_executor.layers.quantization.backends.fp4.fp8_moe import (
        IluFp8MoEMethod,
    )
    from vllm_iluvatar.model_executor.layers.quantization.common import weight_utils
    from vllm_iluvatar.model_executor.layers.quantization.common.moe_compute_binding import (
        pad_ixmm_fp4fp8_config,
    )

    monkeypatch.setattr(weight_utils, "is_dummy_load", lambda: True)
    hidden, intermediate, experts = 608, 288, 2
    selection = select_moe_backend("ivcore30", name="ixmm_fp4fp8", layout="fp4fp8")
    padded = pad_ixmm_fp4fp8_config(
        MoEComputeConfig(hidden, intermediate, experts, experts)
    )
    layer = torch.nn.Module()
    layer.moe_config = SimpleNamespace(
        hidden_dim=hidden,
        hidden_dim_unpadded=hidden,
        intermediate_size_per_partition=intermediate,
        intermediate_size_per_partition_unpadded=intermediate,
        has_bias=False,
        is_act_and_mul=True,
        tp_size=1,
        tp_rank=0,
        ep_rank=0,
        ep_size=1,
    )
    layer.local_num_experts = layer.global_num_experts = experts
    layer.activation = "silu"
    layer.apply_router_weight_on_input = False
    layer.expert_map = None
    method = object.__new__(IluFp8MoEMethod)
    method.moe = layer.moe_config
    method.weight_block_size = (128, 128)
    method._checkpoint_loader = None
    method.selection = selection
    method.quant_method = "legacy"
    method.create_weights(layer, experts, hidden, intermediate, torch.bfloat16)
    spec = get_moe_backend(selection).get_weight_spec("fp4fp8")
    assert padded.intermediate == 384
    assert padded.w13_k == 768
    assert padded.w2_k == 512
    for group, n, k, scale_name in (
        ("w13", 2 * padded.intermediate, padded.w13_k, "w13_weight_scale_inv"),
        ("w2", padded.w2_n, padded.w2_k, "w2_weight_scale_inv"),
    ):
        weight_shape, scale_shape = spec.shapes(experts, n, k)
        assert tuple(getattr(layer, f"{group}_weight").shape) == weight_shape
        assert tuple(getattr(layer, scale_name).shape) == scale_shape
    assert tuple(layer.w13_weight.shape) == (experts, 384, 768)
    assert tuple(layer.w2_weight.shape) == (experts, 256, 768)
