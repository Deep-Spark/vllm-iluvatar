"""Native BF16 expert loading must preserve the established FP4 activation path."""

import re
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
import yaml

from tests.model_executor.layers.quantization import test_ilu_bf16_to_fp4_moe as shared
from vllm_iluvatar.model_executor.layers.quantization.ilu_runtime.config import (
    parse_ilu_runtime_quant_config,
)
from vllm_iluvatar.model_executor.layers.quantization.ilu_runtime.moe.fp16_to_fp4 import (
    IluFp16ToFp4BatchedMoEMethod,
    IluFp16ToFp4OnlineMoEMethod,
)
from vllm_iluvatar.model_executor.layers.quantization.ilu_runtime.registry import (
    IluvatarQuantRegistry,
)


def payload():
    root = Path(__file__).resolve().parents[4]
    return yaml.safe_load(
        (
            root
            / "examples/iluvatar-runtime-quant/stepfun-ai/Step-5-Preview/fp8-f4-all-moe-inline.yaml"
        ).read_text()
    )["additional-config"]["ilu_quant"]


def step5_layer(
    *,
    hidden=256,
    intermediate=256,
    experts=4,
    activation="swiglustep",
    local_experts=None,
):
    mapping = {e: e for e in range(experts)} if local_experts is None else local_experts
    layer = shared._StubRoutedExperts(
        1, 0, mapping, hidden=hidden, intermediate=intermediate
    )
    layer.prefix = "model.layers.88.moe.experts"
    layer.activation = activation
    del layer.swiglu_alpha, layer.swiglu_beta
    layer.swiglu_limit = 7.0
    layer.moe_config.num_experts = experts
    layer.moe_config.ep_rank = 0
    layer.local_num_experts = len(mapping)
    layer.global_num_experts = experts
    layer.apply_router_weight_on_input = False
    layer._ilu_step5_native_activation = True
    layer._ilu_output_scale = 1.0
    return layer


def context(activation="swiglustep"):
    layer = step5_layer(activation=activation)
    config = parse_ilu_runtime_quant_config(
        payload(), model_type="step5", quant_method="fp8"
    )
    group = next(
        g
        for g in config.config_groups
        if g.group_id == "step5_final_bf16_moe_to_ix30_fp4"
    )
    return shared._context(group, layer)


@pytest.mark.parametrize("activation", ["silu", "swiglustep"])
def test_native_loader_preserves_activation_and_standard_compute(
    activation, default_vllm_config
):
    ctx = context(activation)
    method = IluvatarQuantRegistry.create_runtime_method(
        "IluFp16ToFp4BatchedMoEMethod", ctx
    )
    assert type(method) is IluFp16ToFp4BatchedMoEMethod
    config = method._compute_config(ctx.layer)
    assert config.activation == activation
    assert config.limit == 7.0
    calls = []
    method._runtime_weights = object()
    method._compute = SimpleNamespace(
        workspace_spec=lambda *args, **kwargs: SimpleNamespace(
            allocate=lambda device: None
        ),
        run_standard=lambda x, weights, *a, **kw: (calls.append(weights) or x + 1),
    )
    x = torch.zeros((2, 256), dtype=torch.bfloat16)
    y = method.apply(
        ctx.layer,
        x,
        torch.ones((2, 1)),
        torch.zeros((2, 1), dtype=torch.int32),
        None,
        None,
    )
    assert calls == [method._runtime_weights]
    torch.testing.assert_close(y, x + 1)
    # Step5 has no MiniMax alpha/beta activation contract.
    assert not hasattr(ctx.layer, "swiglu_alpha")


def test_bf16_conversion_can_bind_modular_fp4_quantization():
    ctx = context()
    method = IluFp16ToFp4BatchedMoEMethod.from_ilu_runtime_config(ctx)
    method.selection = SimpleNamespace(name="ixmm_fp4fp8")
    ctx.layer.w13_weight_scale = torch.ones((4, 1, 512))
    ctx.layer.w2_weight_scale = torch.ones((4, 1, 256))
    assert method.get_fused_moe_quant_config(ctx.layer) is not None
    original = IluFp16ToFp4OnlineMoEMethod.from_ilu_runtime_config(ctx)
    assert original.get_fused_moe_quant_config(ctx.layer) is None


def test_final_expert_conversion_excludes_other_layers_and_mtp():
    q = payload()
    assert not q["ignore"]
    rule = q["config_groups"]["step5_final_bf16_moe_to_ix30_fp4"]
    pattern = re.compile(rule["targets"][0].removeprefix("re:"))
    assert [
        i for i in range(95) if pattern.fullmatch(f"model.layers.{i}.moe.experts")
    ] == [88, 89, 90]
    assert rule["require"]["original_disposition"] == "ignored"
    assert rule["weights"]["source"] == {"format": "native", "dtypes": ["bfloat16"]}


@pytest.mark.parametrize("layer_id", [88, 89, 90])
def test_fp8_config_preserves_ignored_expert_disposition(layer_id, monkeypatch):
    """Use checkpoint-style weight exclusions, rather than a fabricated context."""
    from vllm.model_executor.layers.quantization.fp8 import Fp8Config

    from vllm_iluvatar.model_executor.layers.quantization.configs.fp8 import (
        IluFp8Config,
    )

    prefix = f"model.layers.{layer_id}.moe.experts"
    config = IluFp8Config(
        is_checkpoint_fp8_serialized=True,
        weight_block_size=[128, 128],
        ignored_layers=[prefix + ".w13_weight", prefix + ".w2_weight"],
    )
    layer = step5_layer()
    original = shared._context(None, layer).original_method
    monkeypatch.setattr(Fp8Config, "get_quant_method", lambda *args: original)
    assert config._is_layer_skipped(prefix)
    method, disposition = config._get_original_method_and_disposition(layer, prefix)
    assert method is original
    assert disposition == "ignored"
    from vllm_iluvatar.model_executor.layers.quantization.ilu_runtime import (
        config as runtime_config,
    )

    setattr(
        config,
        runtime_config._CACHE_ATTR,
        parse_ilu_runtime_quant_config(
            payload(), model_type="step5", quant_method="fp8"
        ),
    )
    selected = config.get_quant_method(layer, prefix)
    assert type(selected) is IluFp16ToFp4BatchedMoEMethod


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires ivcore30 GPU")
@pytest.mark.parametrize("backend", ["torch", "ixformer_native"])
def test_step5_loader_matches_explicit_conversion(
    backend, monkeypatch, default_vllm_config
):
    """Exercise the generic loader/double-load contract with Step5 dispatch."""
    original_stub = shared._StubRoutedExperts

    def stub(*args, **kwargs):
        layer = original_stub(*args, **kwargs)
        layer.activation = "swiglustep"
        layer.swiglu_limit = 7.0
        layer.local_num_experts = layer.moe_config.num_local_experts
        layer.global_num_experts = layer.local_num_experts
        layer.moe_config.num_experts = layer.global_num_experts
        layer.moe_config.ep_rank = 0
        layer.apply_router_weight_on_input = False
        layer._ilu_output_scale = 1.0
        return layer

    monkeypatch.setattr(shared, "_StubRoutedExperts", stub)
    monkeypatch.setattr(
        shared, "IluFp16ToFp4OnlineMoEMethod", IluFp16ToFp4BatchedMoEMethod
    )
    shared._check_load_time_bf16_against_explicit_conversion(backend, monkeypatch)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires ivcore30 GPU")
@pytest.mark.parametrize(
    "hidden,intermediate,experts,tokens,top_k",
    [
        (256, 256, 4, 8, 2),
        (4096, 1536, 8, 24, 8),
    ],
    ids=["small", "step5_top8_small_tiles"],
)
def test_step5_fp4_apply_tracks_original_bf16(
    hidden, intermediate, experts, tokens, top_k, monkeypatch, default_vllm_config
):
    """Compare real FP4 apply against original weights and native Step5 math."""
    from vllm.model_executor.layers.activation import SwigluStepAndMul
    from vllm.model_executor.layers.quantization.fp8 import Fp8Config

    from vllm_iluvatar.model_executor.layers.quantization.conversions.fp8_to_fp4 import (
        Fp8SourceLayout,
    )

    monkeypatch.setattr(
        "vllm.model_executor.layers.quantization.fp8."
        "get_tensor_model_parallel_world_size",
        lambda: 1,
    )
    layer = step5_layer(hidden=hidden, intermediate=intermediate, experts=experts)
    method = IluFp16ToFp4BatchedMoEMethod(
        Fp8Config(
            is_checkpoint_fp8_serialized=True,
            activation_scheme="dynamic",
            weight_block_size=[128, 128],
        ),
        layer,
        source=Fp8SourceLayout(format="fp8-block", block_shape=(128, 128)),
    )
    layer.quant_method = method
    with torch.device("cuda"):
        method.create_weights(
            layer=layer,
            num_experts=experts,
            hidden_size=hidden,
            intermediate_size_per_partition=intermediate,
            params_dtype=torch.bfloat16,
            weight_loader=layer.weight_loader,
        )
    gen = torch.Generator(device="cuda").manual_seed(7)
    ckpt = {}
    for e in range(experts):
        for shard, shape in (
            ("w1", (intermediate, hidden)),
            ("w3", (intermediate, hidden)),
            ("w2", (hidden, intermediate)),
        ):
            weight = (
                torch.randn(shape, generator=gen, dtype=torch.bfloat16, device="cuda")
                * 0.05
            )
            ckpt[e, shard] = weight
            name = "w2_weight" if shard == "w2" else "w13_weight"
            param = getattr(layer, name)
            param.weight_loader(
                param=param,
                loaded_weight=weight,
                weight_name=f"experts.{name}",
                shard_id=shard,
                expert_id=e,
                return_success=True,
            )
    method.process_weights_after_loading(layer)
    x = torch.randn(
        (tokens, hidden), generator=gen, device="cuda", dtype=torch.bfloat16
    )
    ids = torch.randint(
        experts, (tokens, top_k), generator=gen, device="cuda", dtype=torch.int32
    )
    weights = torch.rand((tokens, top_k), generator=gen, device="cuda")
    weights /= weights.sum(-1, keepdim=True)
    got = method.apply(layer, x, weights, ids, None, None).float()
    ref = torch.zeros_like(x, dtype=torch.float32)
    activation = SwigluStepAndMul(limit=7.0)
    for e in range(experts):
        rows, slots = torch.where(ids == e)
        if rows.numel() == 0:
            continue
        gate = x[rows].float() @ ckpt[e, "w1"].float().T
        up = x[rows].float() @ ckpt[e, "w3"].float().T
        act = activation.forward_native(torch.cat((gate, up), dim=-1))
        values = act @ ckpt[e, "w2"].float().T
        ref.index_add_(0, rows, values * weights[rows, slots, None])
    assert torch.isfinite(got).all()
    cosine = torch.nn.functional.cosine_similarity(
        got.flatten(), ref.flatten(), dim=0
    ).item()
    relative_error = ((got - ref).norm() / ref.norm().clamp(min=1e-6)).item()
    print(
        f"Step5 FP4 hidden={hidden} topk={top_k}: cosine={cosine:.6f}, relative_error={relative_error:.6f}"
    )
    assert cosine > 0.95, f"FP4/BF16 cosine={cosine:.6f}"
    assert relative_error < 0.35, f"FP4/BF16 relative_error={relative_error:.6f}"


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires ivcore30 GPU")
def test_packed_bf16_checkpoint_loads_owned_experts(
    tmp_path, monkeypatch, default_vllm_config
):
    """Drive actual safetensors pairing, EP slicing and GPU native conversion."""
    import json

    from safetensors.torch import save_file
    from vllm.model_executor.layers.quantization.fp8 import Fp8Config

    from vllm_iluvatar.model_executor.layers.quantization.conversions.fp8_to_fp4 import (
        Fp8SourceLayout,
    )
    from vllm_iluvatar.model_executor.layers.quantization.ilu_runtime.moe.fp16_to_fp4 import (
        convert_native_to_ix30_fp4,
    )
    from vllm_iluvatar.models.step5.online_moe_loader import Step5OnlineExpertLoader

    monkeypatch.setattr(
        "vllm.model_executor.layers.quantization.fp8."
        "get_tensor_model_parallel_world_size",
        lambda: 1,
    )
    layer = step5_layer(local_experts={2: 0, 3: 1})
    layer.moe_config.ep_rank = 1
    method = IluFp16ToFp4BatchedMoEMethod(
        Fp8Config(
            is_checkpoint_fp8_serialized=True,
            activation_scheme="dynamic",
            weight_block_size=[128, 128],
        ),
        layer,
        source=Fp8SourceLayout(format="fp8-block", block_shape=(128, 128)),
    )
    layer.quant_method = method
    with torch.device("cuda"):
        method.create_weights(
            layer=layer,
            num_experts=2,
            hidden_size=256,
            intermediate_size_per_partition=256,
            params_dtype=torch.bfloat16,
            weight_loader=layer.weight_loader,
        )
    gen = torch.Generator().manual_seed(17)
    banks = {
        f"model.layers.88.moe.{proj}.weight": torch.randn(
            (4, 256, 256), generator=gen, dtype=torch.bfloat16
        )
        for proj in ["gate_proj", "up_proj", "down_proj"]
    }
    save_file(banks, str(tmp_path / "banks.safetensors"))
    (tmp_path / "model.safetensors.index.json").write_text(
        json.dumps({"weight_map": {k: "banks.safetensors" for k in banks}})
    )
    loader = Step5OnlineExpertLoader(tmp_path, {88: layer}, 4)
    assert list(loader.remaining_weights(reversed(list(banks.items())))) == []
    method.process_weights_after_loading(layer)
    assert method._conversions == 6 and not method._staging
    for global_id, local_id in [(2, 0), (3, 1)]:
        for projection, group, offset in [
            ("gate_proj", "w13", 0),
            ("up_proj", "w13", 256),
            ("down_proj", "w2", 0),
        ]:
            native = banks[f"model.layers.88.moe.{projection}.weight"][global_id].cuda()
            expected_w, expected_s = convert_native_to_ix30_fp4(native)
            w = getattr(layer, group + "_weight").data[local_id]
            scale = getattr(layer, group + "_weight_scale").data[local_id]
            if group == "w13":
                w = w.narrow(1, offset, 256)
                scale = scale.narrow(1, offset, 256)
            assert torch.equal(w, expected_w)
            assert torch.equal(scale, expected_s)
