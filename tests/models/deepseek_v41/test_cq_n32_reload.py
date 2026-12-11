"""Ordinary projection fallbacks and layerwise storage reuse for CQ N32."""

from types import SimpleNamespace

import pytest
import torch

from tests.conftest import COREX30_AVAILABLE

if not COREX30_AVAILABLE:
    pytest.skip("requires a CoreX30 device", allow_module_level=True)
pytest.importorskip("dsv41_kernels.ivcore30")
from dsv41_kernels.ivcore30.shared_expert import swizzle_n32
from vllm.model_executor.model_loader.reload import (
    finalize_layerwise_reload,
    initialize_layerwise_reload,
    record_metadata_for_reloading,
)

from vllm_iluvatar.model_executor.layers.quantization.backends.grouped_bmm.deepseek_v4_wo_a import (
    IluV4W8A8BMMLinearMethod,
)
from vllm_iluvatar.models.deepseek_v41.perf.ivcore30.attention import CQAttention
from vllm_iluvatar.models.deepseek_v41.perf.ivcore30.shared_expert import (
    CQSharedMLP,
    prepare_n32_weights,
)

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available(), reason="requires a CQ GPU"
)


@torch.no_grad()
def test_grouped_wo_a_fallback_replays_after_partial_layerwise_reload(
    default_vllm_config,
):
    device = torch.device("cuda", torch.cuda.current_device())
    method_cls = IluV4W8A8BMMLinearMethod
    model = torch.nn.Module()
    groups, rows, width, channels = 2, 4, 128, 64
    g = torch.Generator(device=device).manual_seed(823)
    acts = torch.randint(
        -8, 8, (groups, rows, width), device=device, generator=g, dtype=torch.int8
    )
    scales = torch.rand(groups, rows, device=device, generator=g)

    def checkpoint():
        return (
            torch.randint(
                -7,
                8,
                (groups * channels, width),
                device=device,
                generator=g,
                dtype=torch.int8,
            ),
            torch.rand(groups * channels, 1, device=device, generator=g),
        )

    old, new = checkpoint(), checkpoint()
    for name in ("updated", "untouched"):
        layer = torch.nn.Module()
        layer.quant_method = method_cls(None, {})
        layer.bmm_geom = SimpleNamespace(
            n_local_groups=groups,
            o_lora_rank=channels,
            heads_per_group=1,
            head_dim=width,
        )
        layer.weight = torch.nn.Parameter(old[0].clone(), requires_grad=False)
        layer.weight_scale = torch.nn.Parameter(old[1].clone(), requires_grad=False)
        setattr(model, name, layer)

    record_metadata_for_reloading(model)

    def expected(weights):
        weight, channels_scale = weights
        dequant = weight.view(groups, channels, width).float() * channels_scale.view(
            groups, channels, 1
        )
        return (
            torch.bmm(acts.float() * scales[..., None], dequant.transpose(1, 2))
            .transpose(0, 1)
            .to(torch.bfloat16)
        )

    def make_attention(layer):
        # The shape is legal for ordinary grouped W8A8 but distinct from the
        # specialised N32 kernel's H64 geometry.
        attention = CQAttention.__new__(CQAttention)
        torch.nn.Module.__init__(attention)
        attention.wo_a = layer
        return attention

    out = []
    stable = []
    for layer in (model.updated, model.untouched):
        layer.quant_method.process_weights_after_loading(layer)
        prepare_n32_weights(layer, "W_int8_grouped", "W_int8_scales", grouped=True)
        stable.append(layer.W_int8_grouped.data_ptr())
        out.append(make_attention(layer))

    def run(attn):
        return attn._project_quantized_wo_a(acts, scales, torch.bfloat16)

    torch.testing.assert_close(run(out[0]), expected(old), atol=2e-4, rtol=0.008)
    torch.cuda.synchronize(device)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        captured = run(out[0])

    for names, weights in [(("updated",), new), (("updated", "untouched"), old)]:
        initialize_layerwise_reload(model)
        for name in names:
            layer = getattr(model, name)
            for parameter, value in zip((layer.weight, layer.weight_scale), weights):
                parameter.weight_loader(parameter, value)
        finalize_layerwise_reload(model, default_vllm_config.model_config)
        graph.replay()
        torch.testing.assert_close(captured, expected(weights), atol=2e-4, rtol=0.008)
        torch.testing.assert_close(run(out[1]), expected(old), atol=2e-4, rtol=0.008)
        assert [
            layer.W_int8_grouped.data_ptr()
            for layer in (model.updated, model.untouched)
        ] == stable
        for layer, chk in ((model.updated, weights), (model.untouched, old)):
            ordinary = chk[0].view(groups, channels, width).transpose(1, 2).contiguous()
            assert torch.equal(layer.W_int8_grouped, swizzle_n32(ordinary))


@pytest.mark.parametrize("projection", ["wq_b", "wo_b", "down_proj"])
def test_linear_fallback_restores_logical_channels(projection):
    import ixformer.inference.functions as ixfops
    from vllm import _custom_ops as ops

    device = "cuda"
    g = torch.Generator(device=device).manual_seed(825)
    x = torch.randint(-8, 8, (17, 128), device=device, generator=g, dtype=torch.int8)
    weight = torch.randint(
        -7, 8, (128, 64), device=device, generator=g, dtype=torch.int8
    )
    scales = torch.rand(17, 1, device=device, generator=g)
    channels = torch.rand(64, 1, device=device, generator=g)

    class Linear(torch.nn.Module):
        def forward(self, args):
            if isinstance(args, tuple):
                q, sx, dtype = args
            else:
                dtype = args.dtype
                q, sx, _ = ops.scaled_int8_quant(args, None, None, symmetric=True)
            out = torch.empty((q.shape[0], 64), device=q.device, dtype=dtype)
            ixfops.w8a8(
                q,
                self.weight,
                sx,
                self.weight_scale,
                output=out,
                format="NN",
                out_dtype=dtype,
            )
            return (out, None) if projection == "down_proj" else out

    layer = Linear()
    layer.quant_method = SimpleNamespace(process_weights_after_loading=lambda _: None)
    layer.weight = weight.clone()
    layer.weight_scale = channels.clone()
    layer.tp_size = 1
    layer.reduce_results = True
    layer.input_is_parallel = True
    layer.return_bias = False
    args = (x, scales, torch.bfloat16) if projection != "wo_b" else x.bfloat16()
    reference = layer(args)
    prepare_n32_weights(layer, "weight", "weight_scale")
    if projection == "down_proj":
        holder = SimpleNamespace(down_proj=layer)
        actual = CQSharedMLP._shared_w2(holder, x, scales)
        reference = reference[0]
    else:
        holder = CQAttention.__new__(CQAttention)
        torch.nn.Module.__init__(holder)
        holder.n_local_heads = 1
        holder.head_dim = 64
        setattr(holder, projection, layer)
        if projection == "wq_b":
            actual = holder._wq_b_proj(args).flatten(1)
        else:
            actual = holder._project_grouped_wo_b(args)
    torch.testing.assert_close(actual, reference, rtol=0, atol=0)
