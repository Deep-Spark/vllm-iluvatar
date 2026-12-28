# SPDX-License-Identifier: Apache-2.0
"""MXFP4 load-time conversion, source ownership and exact shard assembly."""

import ast
from pathlib import Path

import pytest
import torch

from tests.conftest import requires_corex30
from tests.mxfp4_reference import mxfp4_channel_int4, pack_ixinfer
from vllm_iluvatar.ilu_util.arch import cuda_arch
from vllm_iluvatar.model_executor.layers.fused_moe.experts.ilu_compute_backend import (
    MoEComputeConfig,
    get_moe_backend,
    make_moe_compute,
    select_moe_backend,
)
from vllm_iluvatar.model_executor.layers.quantization.backends.fp4.mxfp4_moe import (
    select_mxfp4_compute,
)
from vllm_iluvatar.model_executor.layers.quantization.common.mxfp4_loader import (
    Mxfp4LoadSpec,
    Mxfp4UploadBuffer,
    make_mxfp4_loader,
)


@pytest.mark.parametrize("n,k", [(128, 256), (256, 512)])
def test_mxfp4_quantization_and_tn_payload(n, k):
    gen = torch.Generator().manual_seed(23)
    raw = torch.randint(0, 256, (n, k // 2), dtype=torch.uint8, generator=gen)
    exponents = torch.randint(120, 130, (n, k // 32), dtype=torch.uint8, generator=gen)
    raw[0] = 0
    q, scale = mxfp4_channel_int4(raw, exponents)
    # Independently decode interleaved E2M1 values, including signed zero.
    code = torch.empty((n, k), dtype=torch.int64)
    code[:, ::2] = raw & 15
    code[:, 1::2] = raw >> 4
    magnitude = torch.tensor([0, 0.5, 1, 1.5, 2, 3, 4, 6], dtype=torch.float64)[
        code & 7
    ]
    values = (
        magnitude
        * torch.where(code < 8, 1.0, -1.0)
        * (2.0 ** (exponents.double() - 127)).repeat_interleave(32, 1)
    )
    expected_scale = values.abs().amax(1, keepdim=True) / 127
    expected_scale[expected_scale == 0] = 1
    # Quantization arithmetic is explicitly FP32, not a BF16 intermediate.
    expected_scale = expected_scale.float()
    expected_q = (
        ((values.float() / expected_scale).round().clamp(-127, 127) / 18)
        .round()
        .clamp(-8, 7)
        .to(torch.int8)
    )
    torch.testing.assert_close(scale, expected_scale.T, rtol=0, atol=0)
    assert torch.equal(q, expected_q)
    packed = pack_ixinfer(q, "TN").reshape(n, k // 32, 16)
    decoded = (
        torch.cat((packed & 15, (packed >> 4) & 15), -1).reshape(n, k).to(torch.int16)
    )
    decoded = torch.where(decoded >= 8, decoded - 16, decoded).to(torch.int8)
    assert torch.equal(decoded, q)


def test_nan_scale_rejected():
    with pytest.raises(ValueError, match="NaN"):
        mxfp4_channel_int4(
            torch.zeros((128, 128), dtype=torch.uint8),
            torch.full((128, 8), 255, dtype=torch.uint8),
        )


def test_compute_does_not_delegate_to_old_moe_forward():
    root = (
        Path(__file__).parents[4]
        / "vllm_iluvatar/model_executor/layers/fused_moe/experts"
    )
    forbidden = (
        "ilu_mxfp4_fused_moe",
        "ilu_fp8_batch_experts",
        "ilu_w4a8_nn",
        "ilu_compressed_tensors_moe_w4a8_int8",
        "ilu_moe_batch_experts",
        "ilu_moe_standard_experts",
    )
    paths = list(root.glob("ilu_*.py"))
    assert len(paths) >= 4
    for path in paths:
        for node in ast.walk(ast.parse(path.read_text())):
            if isinstance(node, ast.ImportFrom):
                assert not any(
                    (node.module or "").endswith(name) for name in forbidden
                ), path


class ExpertLayer(torch.nn.Module):
    def _map_global_expert_id_to_local_expert_id(self, expert_id):
        return {4: 0, 5: 1}.get(expert_id, -1)


def deliver(layer, shard, expert, tensor, scale=False):
    name = ("w2" if shard == "w2" else "w13") + "_weight" + ("_scale" if scale else "")
    param = getattr(layer, name)
    return param.weight_loader(param, tensor, name, shard, expert, return_success=True)


def loader_for(
    layer,
    backend,
    layout,
    device="cpu",
    tp=1,
    rank=0,
    width=256,
    logical=None,
    w2_k_padded=None,
    quant_method="legacy",
):
    arch = "ivcore11" if backend == "ixinfer_w4a8" else "ivcore30"
    selection = select_moe_backend(arch, name=backend, layout=layout)
    spec = get_moe_backend(selection).get_weight_spec(layout)
    loader = make_mxfp4_loader(
        spec,
        Mxfp4LoadSpec(
            2, 512, width, tp, rank, logical, w2_k_padded, quant_method=quant_method
        ),
    )
    with torch.device(device):
        loader.create_weights(layer, {})
    loader.bind_upload_buffer(
        Mxfp4UploadBuffer(loader.staging_bytes, layer.w13_weight.device)
    )
    if device == "cpu":
        # CPU cases isolate checkpoint ownership/assembly from native kernels.
        # Production always invokes the native converter on the target device.
        def reference_convert(weight, scale, target, target_scale):
            q, channel = mxfp4_channel_int4(weight.view(torch.uint8), scale)
            target.copy_(pack_ixinfer(q, layout))
            target_scale.copy_(channel)

        loader.convert_shard = reference_convert
    return loader


@requires_corex30
@pytest.mark.parametrize("local_width", [256, 384])
def test_per32_mxfp4_routed_expert_gemm(local_width):
    hidden, tp = 512, 2
    global_width = local_width * tp
    selection = select_mxfp4_compute("ivcore30", "ixmm_mxfp4fp8")
    compute = make_moe_compute(
        MoEComputeConfig(hidden, local_width, 2, 6, limit=7.0), selection
    )
    layer = ExpertLayer()
    loader = loader_for(
        layer,
        selection.name,
        selection.layout,
        "cuda",
        tp=tp,
        rank=1,
        width=local_width,
    )
    generator = torch.Generator().manual_seed(43)
    expected = {}
    # Each group contains -1, 0, 1, 2 and one outlier of 3 in E2M1.
    codes = torch.tensor([10, 0, 2, 4] * 7 + [10, 0, 2, 5], dtype=torch.uint8)
    magnitude = torch.tensor([0, 0.5, 1, 1.5, 2, 3, 4, 6])
    for expert in (4, 5):
        for shard in ("w1", "w3", "w2"):
            n, k = (hidden, global_width) if shard == "w2" else (global_width, hidden)
            offsets = torch.randint(32, (n, k // 32, 1), generator=generator)
            nibble = codes[(torch.arange(32) + offsets) % 32].flatten(1)
            packed = nibble[:, ::2] | (nibble[:, 1::2] << 4)
            scale = torch.randint(
                123, 131, (n, k // 32), dtype=torch.uint8, generator=generator
            )
            assert deliver(layer, shard, expert, scale, scale=True)
            assert deliver(layer, shard, expert, packed)
            values = magnitude[(nibble & 7).long()] * torch.where(nibble < 8, 1, -1)
            values *= torch.exp2(scale.float() - 127).repeat_interleave(32, dim=1)
            expected[expert, shard] = (
                values[:, local_width:] if shard == "w2" else values[local_width:]
            )
    weights = loader.finalize()
    compute.validate_weights(weights)

    for prefix, k in (("w13", hidden), ("w2", local_width)):
        for rows in (32, 96):
            # One-hot inputs sample K across scale groups in both GEMM modes.
            columns = torch.randperm(k, generator=generator)[:rows]
            x = torch.eye(k)[columns].to(torch.float8_e4m3fn).cuda()
            layout = torch.tensor(
                [[0, rows // 2, 0], [rows // 2, rows, 1]],
                dtype=torch.int32,
                device="cuda",
            )
            out = compute.gemm(
                weights, x, torch.ones(rows, device="cuda"), prefix, layout
            )
            for i, expert in enumerate((4, 5)):
                reference = (
                    expected[expert, "w2"]
                    if prefix == "w2"
                    else torch.cat((expected[expert, "w1"], expected[expert, "w3"]))
                )
                span = slice(i * rows // 2, (i + 1) * rows // 2)
                torch.testing.assert_close(
                    out[span].cpu().float(), reference.T[columns[span]], rtol=0, atol=0
                )


@pytest.fixture
def per32_diagonal_experts():
    selection = select_mxfp4_compute("ivcore30", "ixmm_mxfp4fp8")
    compute = make_moe_compute(MoEComputeConfig(512, 256, 2, 6, limit=7.0), selection)
    layer = ExpertLayer()
    loader = loader_for(layer, selection.name, selection.layout, "cuda")
    diag = torch.arange(256)
    for expert in (4, 5):
        for shard in ("w1", "w3", "w2"):
            n, k = (512, 256) if shard == "w2" else (256, 512)
            codes = torch.zeros((n, k), dtype=torch.uint8)
            codes[diag, diag] = 2  # E2M1 +1
            # Expert 5 doubles the up projection through its UE8M0 scale.
            exponent = 128 if expert == 5 and shard == "w3" else 127
            scale = torch.full((n, k // 32), exponent, dtype=torch.uint8)
            assert deliver(layer, shard, expert, codes[:, ::2] | (codes[:, 1::2] << 4))
            assert deliver(layer, shard, expert, scale, scale=True)
    return compute, loader.finalize()


@requires_corex30
def test_per32_gemm_prefers_explicit_ixmm(per32_diagonal_experts, monkeypatch):
    from ixformer.core import config
    from ixformer.inference.backend_registry import registry

    compute, weights = per32_diagonal_experts
    op = "group_gemm_mxfp4_fp8"
    monkeypatch.setattr(config, "IXFORMER_KERNEL_BACKEND", f"{op}:torch")
    resolve = registry.resolve
    assert resolve(op) == "torch"
    selected = []

    def record_backend(name, *args, **kwargs):
        backend = resolve(name, *args, **kwargs)
        if name == op:
            selected.append(backend)
        return backend

    monkeypatch.setattr(registry, "resolve", record_backend)
    x = torch.zeros((2, 256), dtype=torch.float8_e4m3fn, device="cuda")
    layout = torch.tensor([[0, 1], [1, 2]], dtype=torch.int32, device="cuda")
    compute.gemm(weights, x, torch.ones(2, device="cuda"), "w2", layout)
    assert selected == ["ixmm"]


@requires_corex30
def test_per32_standard_routing_and_topk(per32_diagonal_experts):
    compute, weights = per32_diagonal_experts
    # One live channel per token makes both per-token FP8 quantizations exact
    # up to BF16 rounding. The two experts compute silu(x)*x and twice that.
    x = torch.eye(4, 512, dtype=torch.bfloat16, device="cuda")
    x *= torch.tensor([1, -1, 2, -2], device="cuda")[:, None]
    ids = torch.tensor(
        [[4, 5], [5, 4], [4, 1], [1, 5]], device="cuda", dtype=torch.int32
    )
    scores = torch.tensor(
        [[0.25, 0.75], [0.25, 0.75], [0.5, 0.5], [0.5, 0.5]], device="cuda"
    )
    expert_map = torch.tensor([-1, -1, -1, -1, 0, 1], device="cuda", dtype=torch.int32)
    actual = compute.run_standard(
        x,
        weights,
        scores,
        ids,
        expert_map,
        workspace=compute.workspace_spec(ids.numel(), x.dtype).allocate(x.device),
    )
    gain = torch.tensor([1.75, 1.25, 0.5, 1.0], device="cuda")
    expected = torch.nn.functional.silu(x.float()) * x * gain[:, None]
    torch.testing.assert_close(actual.float(), expected, rtol=0.016, atol=0)


@requires_corex30
def test_per32_batched_valid_rows(per32_diagonal_experts):
    compute, weights = per32_diagonal_experts
    capacity = 4
    x = torch.eye(2 * capacity, 512, dtype=torch.bfloat16, device="cuda").view(
        2, capacity, 512
    )
    x[1].neg_()
    counts = torch.tensor([3, 1], device="cuda", dtype=torch.int32)
    output = torch.full_like(x, torch.nan)
    actual = compute.run_batched(
        x,
        weights,
        None,
        counts,
        output=output,
        workspace=compute.workspace_spec(2 * capacity, x.dtype, batched=True).allocate(
            x.device
        ),
    )
    assert actual is output
    for expert, valid_rows in enumerate((3, 1)):
        rows = x[expert, :valid_rows].float()
        expected = torch.nn.functional.silu(rows) * rows * (expert + 1)
        torch.testing.assert_close(
            output[expert, :valid_rows].float(), expected, rtol=0.016, atol=0
        )


@requires_corex30
def test_per32_mxfp4_loader_rejects_reserved_scale():
    layer = ExpertLayer()
    loader = loader_for(layer, "ixmm_mxfp4fp8", "mxfp4fp8", "cuda")
    for expert in (4, 5):
        for shard in ("w1", "w3", "w2"):
            n, k = (512, 256) if shard == "w2" else (256, 512)
            scale = torch.full((n, k // 32), 127, dtype=torch.uint8)
            if expert == 5 and shard == "w3":
                scale[-1, -1] = 255
            assert deliver(
                layer, shard, expert, torch.zeros((n, k // 2), dtype=torch.uint8)
            )
            assert deliver(layer, shard, expert, scale, scale=True)
    with pytest.raises(ValueError, match="non-finite"):
        loader.finalize()


@pytest.mark.parametrize(
    "backend,layout,device,method",
    [
        ("ixinfer_w4a8", "TN", "cpu", "legacy"),
        ("ixinfer_w4a8", "NN", "cpu", "legacy"),
        ("ixinfer_w4a8", "TN", "cuda", "legacy"),
        ("ixinfer_w4a8", "NN", "cuda", "legacy"),
        ("ixmm_w4a8", "NN", "cuda", "legacy"),
        ("ixmm_fp4fp8", "fp4fp8", "cuda", "legacy"),
    ]
    + [
        (backend, layout, "cuda", method)
        for backend, layout in (
            ("ixinfer_w4a8", "NN"),
            ("ixinfer_w4a8", "TN"),
            ("ixmm_w4a8", "NN"),
        )
        for method in ("humming", "mse", "mse_rescaled")
    ],
)
@pytest.mark.parametrize("tp,rank", [(1, 0), (2, 1), (4, 3), (8, 7)])
def test_streamed_shards_match_whole_expert(backend, layout, device, method, tp, rank):
    if device == "cuda":
        if not torch.cuda.is_available():
            pytest.skip("CUDA required")
        if (backend == "ixmm_fp4fp8" and cuda_arch() != "ivcore30") or (
            backend == "ixinfer_w4a8" and layout == "NN" and cuda_arch() != "ivcore11"
        ):
            pytest.skip("Unsupported device/backend combination")
    if tp == 8 and backend != "ixinfer_w4a8":
        pytest.skip("IxInfer TP8 padding case")
    if tp == 4 and (backend, layout) != ("ixinfer_w4a8", "TN"):
        pytest.skip("IxInfer TN TP4 padding case")
    logical = {4: 576, 8: 288}.get(tp, 256)
    width = 320 if tp == 8 and layout == "NN" else logical
    w2_k = {4: 640, 8: 384}[tp] if layout == "TN" and tp in (4, 8) else width
    torch.manual_seed(43)
    layer = ExpertLayer()
    loader = loader_for(
        layer, backend, layout, device, tp, rank, width, logical, w2_k, method
    )
    pointers = {k: v.data_ptr() for k, v in layer.named_parameters()}
    sources = {}
    for shard, n, k in (
        ("w1", logical * tp, 512),
        ("w3", logical * tp, 512),
        ("w2", 512, logical * tp),
    ):
        sources[shard] = (
            torch.randint(0, 256, (2, n, k // 2), dtype=torch.uint8),
            torch.randint(119, 126, (2, n, k // 32), dtype=torch.uint8),
        )
    assert not deliver(layer, "w1", 99, sources["w1"][0][0])
    for expert in (1, 0):
        for shard in ("w3", "w2", "w1"):
            for scale in (True, False) if expert else (False, True):
                src = sources[shard][int(scale)][expert].clone()
                assert deliver(
                    layer,
                    shard,
                    expert + 4,
                    src.view(torch.float8_e8m0fnu) if scale else src,
                    scale,
                )
                src.zero_()  # Loader must own the first pending shard.
    weights = loader.finalize()
    assert not loader._pending
    assert pointers == {k: v.data_ptr() for k, v in layer.named_parameters()}
    assert weights.w13_weight is layer.w13_weight
    for group in ("w13", "w2"):
        local = []
        for scale in (False, True):
            if group == "w13":
                tensor = torch.cat(
                    [
                        torch.nn.functional.pad(
                            sources[shard][int(scale)][
                                :, rank * logical : (rank + 1) * logical
                            ],
                            (0, 0, 0, width - logical),
                        )
                        for shard in ("w1", "w3")
                    ],
                    1,
                )
            else:
                length = logical // (32 if scale else 2)
                tensor = sources["w2"][int(scale)][
                    :, :, rank * length : (rank + 1) * length
                ]
                tensor = torch.nn.functional.pad(
                    tensor, (0, (w2_k - logical) // (32 if scale else 2))
                )
            local.append(tensor.to(device).contiguous())
        w, s = local
        if method != "legacy":
            from ixformer.inference import functions as ops

            actual = getattr(layer, group + "_weight")
            expected = torch.empty_like(actual)
            scales = torch.empty_like(getattr(layer, group + "_weight_scale"))
            for expert in range(2):
                ops.mxfp4_to_w4a8(
                    w[expert],
                    s[expert],
                    expected[expert],
                    scales[expert],
                    weight_format=loader.weight_format,
                    quant_method=method,
                    backend="torch",
                )
        elif backend == "ixmm_fp4fp8":
            from ixformer.inference import functions as ops

            expected, scales = ops.preprocess_weight_for_ixmm(
                w.view(torch.int8), s.view(torch.float8_e8m0fnu)
            )
        else:
            pairs = [mxfp4_channel_int4(w[e], s[e]) for e in range(2)]
            if backend == "ixmm_w4a8":
                from ixmm.gemm.i4_i8_fp16 import preswizzle_w4a8_weight

                expected = preswizzle_w4a8_weight(
                    torch.stack([q.T.contiguous() for q, _ in pairs])
                )
                scales = torch.stack([s * 18 for _, s in pairs])
            else:
                expected = torch.stack([pack_ixinfer(q, layout) for q, _ in pairs])
                scales = torch.stack([s for _, s in pairs])
        torch.testing.assert_close(
            getattr(layer, group + "_weight"), expected, rtol=0, atol=0
        )
        actual_scales = getattr(layer, group + "_weight_scale")
        if device == "cuda" and backend != "ixmm_fp4fp8":
            # Native division is correctly rounded; Torch may use reciprocal
            # multiplication. IxMM adds a multiply by 18 (one more rounding).
            # Packed INT4 bytes above must still match exactly.
            ulps = (actual_scales.view(torch.int32) - scales.view(torch.int32)).abs()
            assert (ulps <= (2 if backend == "ixmm_w4a8" else 1)).all()
        elif backend == "ixmm_fp4fp8":
            torch.testing.assert_close(actual_scales, scales, rtol=2e-7, atol=0)
        else:
            torch.testing.assert_close(actual_scales, scales, rtol=0, atol=0)
    with pytest.raises(RuntimeError, match="finalized"):
        loader.finalize()


def test_missing_duplicate_and_failed_loads():
    layer = ExpertLayer()
    loader = loader_for(layer, "ixinfer_w4a8", "TN")
    w = torch.zeros((256, 256), dtype=torch.uint8)
    s = torch.full((256, 16), 120, dtype=torch.uint8)
    with pytest.raises(RuntimeError, match="Missing"):
        loader.finalize()
    deliver(layer, "w1", 4, w)
    with pytest.raises(ValueError, match="Duplicate"):
        deliver(layer, "w1", 4, w)
    with pytest.raises(ValueError, match="expected"):
        deliver(layer, "w2", 4, w)
    s.fill_(255)
    with pytest.raises(ValueError, match="NaN"):
        deliver(layer, "w1", 4, s, True)
    with pytest.raises(RuntimeError, match="failed"):
        loader.finalize()


def test_loader_rejects_different_scale_contract():
    from dataclasses import replace

    layer = ExpertLayer()
    loader = loader_for(layer, "ixinfer_w4a8", "NN")
    with pytest.raises(ValueError, match="contract"):
        make_mxfp4_loader(
            replace(loader.weight_spec, code_multiplier=1), loader.load_spec
        )


@pytest.mark.parametrize(
    "mode,expected_fmt",
    [
        ("ixinfer_w4a8_nn_v2", "ixinfer_nn"),
        ("ixinfer_w4a8_tn_v2", "ixinfer_tn"),
        ("ixmm_w4a8_nn", "ixmm_nn"),
    ],
)
@pytest.mark.parametrize("method", [None, "legacy", "humming", "mse", "mse_rescaled"])
def test_w4a8_online_quant_method(monkeypatch, mode, expected_fmt, method):
    from types import SimpleNamespace
    from unittest.mock import create_autospec

    from vllm_iluvatar.config import ilu_compute
    from vllm_iluvatar.ilu_util import arch
    from vllm_iluvatar.model_executor.layers.quantization.backends.fp4.mxfp4_moe import (
        make_mxfp4_method,
    )
    from vllm_iluvatar.model_executor.layers.quantization.common import mxfp4_loader
    from vllm_iluvatar.model_executor.layers.quantization.common.moe_compute_binding import (
        MoEComputeBindingMixin,
    )

    moe = {"mode": mode}
    if method is not None:
        moe["quant_method"] = method
    monkeypatch.setattr(arch, "cuda_arch", lambda: "ivcore11")
    monkeypatch.setattr(
        ilu_compute,
        "get_current_vllm_config",
        lambda: SimpleNamespace(additional_config={"ilu_compute": {"moe": moe}}),
    )
    monkeypatch.setattr(
        MoEComputeBindingMixin,
        "_compute_config",
        lambda *_: MoEComputeConfig(512, 256, 1, 1),
    )
    layer = ExpertLayer()
    layer.expert_map = None
    layer.moe_config = SimpleNamespace(
        intermediate_size_per_partition_unpadded=256,
        hidden_dim_unpadded=512,
        has_bias=False,
        is_act_and_mul=True,
        tp_size=1,
        tp_rank=0,
        max_capture_size=16,
    )

    def convert(
        weight,
        scale,
        target,
        target_scale,
        *,
        weight_format,
        backend,
        quant_method="legacy",
    ):
        pass

    converter = create_autospec(convert)
    converter.direct_quant_formats = frozenset({"ixinfer_tn", "ixinfer_nn", "ixmm_nn"})
    monkeypatch.setattr(mxfp4_loader, "_native_converter", lambda _: converter)
    selected = make_mxfp4_method(layer)
    selected.create_weights(layer, 1, 512, 256, torch.bfloat16)
    loader = selected._checkpoint_loader
    inputs = tuple(object() for _ in range(4))
    loader.convert_shard(*inputs)
    kwargs = {"weight_format": expected_fmt, "backend": "ixformer_native"}
    if method in ("mse", "humming", "mse_rescaled"):
        kwargs["quant_method"] = method
    converter.assert_called_once_with(*inputs, **kwargs)


@pytest.mark.parametrize("method", ["legacy", "humming", "mse", "mse_rescaled"])
def test_loader_checks_old_converter_before_creating_weights(monkeypatch, method):
    from unittest.mock import create_autospec

    from vllm_iluvatar.model_executor.layers.quantization.common import mxfp4_loader

    def old_convert(weight, scale, target, target_scale, *, weight_format, backend):
        pass

    converter = create_autospec(old_convert)
    monkeypatch.setattr(mxfp4_loader, "_native_converter", lambda _: converter)
    selection = select_moe_backend("ivcore11", name="ixinfer_w4a8", layout="NN")
    spec = get_moe_backend(selection).get_weight_spec("NN")
    load_spec = Mxfp4LoadSpec(1, 512, 256, quant_method=method)
    if method == "legacy":
        loader = make_mxfp4_loader(spec, load_spec)
        inputs = tuple(object() for _ in range(4))
        loader.convert_shard(*inputs)
        converter.assert_called_once_with(
            *inputs, weight_format="ixinfer_nn", backend="ixformer_native"
        )
    else:
        with pytest.raises(
            RuntimeError, match="upgrade ixformer before loading weights"
        ):
            make_mxfp4_loader(spec, load_spec)
        converter.assert_not_called()


@pytest.mark.parametrize(
    "backend,layout,allowed",
    [
        ("ixinfer_w4a8", "NN", True),
        ("ixinfer_w4a8", "TN", False),
        ("ixmm_w4a8", "NN", False),
    ],
)
def test_loader_rejects_ixformer_without_tn_or_ixmm_direct_quant_support(
    monkeypatch, backend, layout, allowed
):
    from unittest.mock import create_autospec

    from vllm_iluvatar.model_executor.layers.quantization.common import mxfp4_loader

    def nn_only_convert(
        weight,
        scale,
        target,
        target_scale,
        *,
        weight_format,
        backend,
        quant_method="legacy",
    ):
        pass

    converter = create_autospec(nn_only_convert)
    monkeypatch.setattr(mxfp4_loader, "_native_converter", lambda _: converter)
    selection = select_moe_backend("ivcore11", name=backend, layout=layout)
    spec = get_moe_backend(selection).get_weight_spec(layout)
    load_spec = Mxfp4LoadSpec(1, 512, 256, quant_method="mse_rescaled")
    if allowed:
        loader = make_mxfp4_loader(spec, load_spec)
        assert loader is not None
    else:
        with pytest.raises(
            RuntimeError, match="upgrade ixformer before loading weights"
        ):
            make_mxfp4_loader(spec, load_spec)
        converter.assert_not_called()


def test_native_converter_does_not_fall_back_to_torch(monkeypatch):
    from ixformer.inference.backend_registry import registry

    from vllm_iluvatar.model_executor.layers.quantization.common.mxfp4_loader import (
        _native_converter,
    )

    _native_converter.cache_clear()
    monkeypatch.setattr(registry, "available_backends", lambda name: ["torch"])
    with pytest.raises(RuntimeError, match="requires native"):
        _native_converter("mxfp4_to_w4a8")
    _native_converter.cache_clear()


@pytest.mark.parametrize("method", ["humming", "mse", "mse_rescaled"])
@pytest.mark.parametrize(
    "arch,backend,layout",
    [
        ("ivcore11", "ixinfer_w4a8_nn_v1", "NN"),
        ("ivcore30", "ixmm_fp4fp8", "fp4fp8"),
        ("ivcore30", "ixmm_mxfp4fp8", "mxfp4fp8"),
    ],
)
def test_quant_method_rejects_other_weight_formats(method, arch, backend, layout):
    selection = select_moe_backend(arch, name=backend, layout=layout)
    spec = get_moe_backend(selection).get_weight_spec(layout)
    with pytest.raises(
        ValueError,
        match="requires one of \\(ixinfer_w4a8_nn_v2, ixinfer_w4a8_tn_v2, ixmm_w4a8_nn\\)",
    ):
        make_mxfp4_loader(spec, Mxfp4LoadSpec(1, 512, 256, quant_method=method))


@pytest.mark.parametrize(
    "intermediate,unpadded,expected",
    [(288, None, 320), (288, 288, 320), (320, 288, 320), (576, None, 576)],
)
def test_mxfp4_nn_runtime_geometry_aligns_both_projections(
    monkeypatch, intermediate, unpadded, expected
):
    from types import SimpleNamespace

    from vllm_iluvatar.model_executor.layers.fused_moe.experts.ilu_compute_backend import (
        MoEComputeConfig,
        make_moe_compute,
    )
    from vllm_iluvatar.model_executor.layers.quantization.backends.fp4.mxfp4_moe import (
        IluMxfp4MoEMethod,
    )
    from vllm_iluvatar.model_executor.layers.quantization.common.moe_compute_binding import (
        MoEComputeBindingMixin,
    )

    config = MoEComputeConfig(5120, intermediate, 2, 2)
    monkeypatch.setattr(MoEComputeBindingMixin, "_compute_config", lambda *_: config)
    method = object.__new__(IluMxfp4MoEMethod)
    method.selection = select_moe_backend("ivcore11", name="ixinfer_w4a8", layout="NN")
    layer = SimpleNamespace(
        moe_config=SimpleNamespace(intermediate_size_per_partition_unpadded=unpadded)
    )
    runtime = method._compute_config(layer)
    backend = make_moe_compute(runtime, method.selection)
    assert backend.intermediate == expected
    assert (2 * runtime.intermediate) % 128 == 0
    assert runtime.w2_k % 64 == 0


def test_ixmm_fp4fp8_tp8_slices_before_padding(monkeypatch):
    from vllm_iluvatar.model_executor.layers.quantization.common import mxfp4_loader

    selection = select_moe_backend("ivcore30", name="ixmm_fp4fp8", layout="fp4fp8")
    spec = get_moe_backend(selection).get_weight_spec("fp4fp8")
    loader = make_mxfp4_loader(spec, Mxfp4LoadSpec(2, 512, 288, 8, 7))
    layer = ExpertLayer()
    loader.create_weights(layer, {})
    loader.bind_upload_buffer(
        Mxfp4UploadBuffer(loader.staging_bytes, layer.w2_weight.device)
    )
    assert layer.w13_weight.shape == (2, 256, 576)
    assert layer.w2_weight.shape == (2, 256, 512)
    assert layer.w2_weight_scale.shape == (2, 2, 512)

    def capture(weight, scale, target, target_scale, *, backend):
        assert backend == "ixformer_native"
        assert weight.shape == (512, 256)
        assert scale.shape == (512, 16)
        assert (weight[:, :144] == 0x22).all()
        assert (scale[:, :9] == 123).all()
        assert (weight[:, 144:] == 0).all()
        assert (scale[:, 9:] == 0).all()
        target.zero_()
        target_scale.fill_(1)

    monkeypatch.setattr(mxfp4_loader, "_native_converter", lambda _: capture)
    assert loader.source_shape("w13", False) == (2304, 256)
    assert loader.source_shape("w2", False) == (512, 1152)
    assert loader.source_shape("w2", True) == (512, 72)
    weight = torch.full((512, 1152), 0x11, dtype=torch.uint8)
    scale = torch.full((512, 72), 120, dtype=torch.uint8)
    weight[:, 7 * 144 :] = 0x22
    scale[:, 7 * 9 :] = 123
    assert deliver(layer, "w2", 4, scale.view(torch.float8_e8m0fnu), scale=True)
    assert deliver(layer, "w2", 4, weight)


@pytest.mark.parametrize("source", ["MXFP4", "MXFP8"])
def test_ixinfer_nn_v1_mx_shards(source):
    from dataclasses import replace

    from ixformer.inference import functions as ops

    from vllm_iluvatar.config.ilu_compute import select_four_bit_expert_compute
    from vllm_iluvatar.model_executor.layers.quantization.common.block_fp8_loader import (
        BlockFp8LoadSpec,
    )
    from vllm_iluvatar.model_executor.layers.quantization.common.mxfp8_loader import (
        make_mxfp8_loader,
    )

    selection = select_four_bit_expert_compute(
        "ivcore11", "ixinfer_w4a8_nn_v1", source=source
    )
    spec = get_moe_backend(selection).get_weight_spec("NN")
    cfg = (
        Mxfp4LoadSpec(1, 512, 256)
        if source == "MXFP4"
        else BlockFp8LoadSpec(1, 512, 256, (1, 32))
    )
    factory = make_mxfp4_loader if source == "MXFP4" else make_mxfp8_loader
    with pytest.raises(ValueError, match="full expert K"):
        factory(spec, replace(cfg, tp_size=2))
    if not torch.cuda.is_available() or cuda_arch() != "ivcore11":
        pytest.skip("BI150 native conversion required")
    loader = factory(spec, cfg)
    layer = ExpertLayer()
    with torch.device("cuda"):
        loader.create_weights(layer, {})
    loader.bind_upload_buffer(
        Mxfp4UploadBuffer(loader.staging_bytes, layer.w2_weight.device)
    )
    gen = torch.Generator().manual_seed(17)
    for shard in ("w3", "w2", "w1"):
        n, k = (512, 256) if shard == "w2" else (256, 512)
        codes = torch.randint(16, (n, k), generator=gen, dtype=torch.uint8)
        codes[0].zero_()
        magnitudes = torch.tensor([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0])
        values = (magnitudes[(codes & 7).long()] * torch.where(codes < 8, 1, -1)).to(
            torch.float8_e4m3fn
        )
        raw = codes[:, ::2] | (codes[:, 1::2] << 4) if source == "MXFP4" else values
        exponents = torch.randint(
            116, 133, (n, k // 32), generator=gen, dtype=torch.uint8
        )
        assert deliver(layer, shard, 4, raw)
        assert deliver(layer, shard, 4, exponents, scale=True)
        w = torch.empty(k, n // 2, dtype=torch.int8, device="cuda")
        s = torch.empty(1, n, device="cuda")
        ops.fp8_block_to_w4a8(
            values.cuda(),
            exponents.view(torch.float8_e8m0fnu).float().cuda(),
            w,
            s,
            block_shape=(1, 32),
            weight_format="ixinfer_nn_v1",
            backend="torch",
        )
        group = "w2" if shard == "w2" else "w13"
        off = n if shard == "w3" else 0
        actual = getattr(layer, group + "_weight")[0, :, off // 2 : (off + n) // 2]
        actual_s = getattr(layer, group + "_weight_scale")[0, :, off : off + n]
        torch.testing.assert_close(actual, w, rtol=0, atol=0)
        torch.testing.assert_close(actual_s, s, rtol=2e-7, atol=0)
    loader.finalize()


def test_dummy_mxfp4_ixmm_keeps_logical_n_and_pads_k(monkeypatch):
    """MXFP4 ix30 dummy allocate must keep N and only pad w2 K to 256."""
    from types import SimpleNamespace

    from vllm_iluvatar.model_executor.layers.quantization.backends.fp4.mxfp4_moe import (
        IluMxfp4MoEMethod,
    )
    from vllm_iluvatar.model_executor.layers.quantization.common import weight_utils

    monkeypatch.setattr(weight_utils, "is_dummy_load", lambda: True)
    hidden, intermediate, unpadded, experts = 512, 320, 288, 2
    selection = select_moe_backend("ivcore30", name="ixmm_fp4fp8", layout="fp4fp8")
    layer = ExpertLayer()
    layer.moe_config = SimpleNamespace(
        hidden_dim=hidden,
        hidden_dim_unpadded=hidden,
        intermediate_size_per_partition=intermediate,
        intermediate_size_per_partition_unpadded=unpadded,
        has_bias=False,
        is_act_and_mul=True,
        tp_size=1,
        tp_rank=0,
        ep_rank=0,
        ep_size=1,
        max_capture_size=16,
        use_deepep_ht_kernels=False,
    )
    layer.local_num_experts = layer.global_num_experts = experts
    layer.activation = "silu"
    layer.apply_router_weight_on_input = False
    layer.expert_map = None
    method = IluMxfp4MoEMethod(layer.moe_config, selection)
    method.create_weights(layer, experts, hidden, intermediate, torch.bfloat16)
    compute = method._compute_config(layer)
    spec = get_moe_backend(selection).get_weight_spec("fp4fp8")
    assert compute.intermediate == unpadded
    assert compute.w2_k == 512
    assert 2 * compute.intermediate == 576
    assert tuple(layer.w13_weight.shape) == spec.shapes(experts, 576, hidden)[0]
    assert tuple(layer.w2_weight.shape) == spec.shapes(experts, hidden, 512)[0]
    assert tuple(layer.w13_weight.shape) == (experts, 256, 576)
    assert tuple(layer.w2_weight.shape) == (experts, 256, 512)


def test_ixmm_mxfp4fp8_pads_w2_k_to_64():
    from vllm_iluvatar.model_executor.layers.quantization.common.moe_compute_binding import (
        pad_ixmm_fp4fp8_k_config,
        pad_ixmm_mxfp4fp8_k_config,
    )

    aligned = MoEComputeConfig(512, 384, 2, 2)
    padded = pad_ixmm_mxfp4fp8_k_config(aligned)
    assert padded.intermediate == 384
    assert padded.w2_k == 384
    assert pad_ixmm_fp4fp8_k_config(aligned).w2_k == 512
    selection = select_moe_backend("ivcore30", name="ixmm_mxfp4fp8", layout="mxfp4fp8")
    backend = get_moe_backend(selection)
    assert backend.padded_config(aligned).w2_k == 384
    illegal = backend.padded_config(MoEComputeConfig(512, 96, 2, 2))
    assert backend.dimension_error(illegal, "mxfp4fp8") is not None
