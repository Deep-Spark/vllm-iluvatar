# SPDX-License-Identifier: Apache-2.0
"""Checkpoint and dispatch contracts for Hy4.1 Flash mixed precision."""

from types import SimpleNamespace

import pytest
import torch
from safetensors.torch import save_file

from vllm_iluvatar.models.hy_v4_flash.dfly import _read_draft_tensor, draft_query_width
from vllm_iluvatar.models.hy_v4_flash.model import _load_int4_experts


def _checkpoint(codes):
    shifts = torch.arange(8) * 4
    return ((codes.int().unflatten(-1, (-1, 8)) + 8) << shifts).sum(-1).int()


def test_group128_repack_preserves_codes_and_expert_shard():
    gen = torch.Generator().manual_seed(22)
    codes = torch.randint(-8, 8, (4, 64, 256), dtype=torch.int8, generator=gen)
    scales = torch.rand(4, 64, 2, generator=gen).bfloat16()
    prefix = "layers.1.mlp.experts."
    name = prefix + "routed_experts.w13_weight"
    w = torch.empty((2, 256, 32), dtype=torch.int8)
    s = torch.empty((2, 2, 64))
    params = {name: w, name + "_scale": s}
    for p in params.values():
        p.unpacked_dims = (64, 256)
        p.local_expert_range = (2, 4)
    assert (
        _load_int4_experts(
            params, prefix + "gate_up_proj_packed", _checkpoint(codes), 4
        )
        == name
    )
    assert (
        _load_int4_experts(params, prefix + "gate_up_proj_scale", scales, 4)
        == name + "_scale"
    )
    torch.testing.assert_close(s, scales[2:].transpose(1, 2).float(), rtol=0, atol=0)
    # Inverse ixInfer NN v1 layout. Check every signed nibble, including -8.
    halves = w.reshape(2, 256, 2, 16)
    values = torch.cat((halves << 4 >> 4, halves >> 4), dim=-1)
    decoded = values.view(2, 8, 2, 16, 2, 2, 16).transpose(2, 5).reshape(2, 256, 64)
    assert torch.equal(decoded.transpose(1, 2), codes[2:])
    with pytest.raises(ValueError):
        _load_int4_experts(params, prefix + "gate_up_proj_scale", scales[:, :, :1], 4)


def test_draft_correction_uses_checkpoint_groups(tmp_path):
    name = "model.dfly_layers.logit_correction.gate_proj.weight"
    codes = torch.arange(-8, 8, dtype=torch.int8).repeat(2, 16)
    scales = torch.tensor([[0.25, 0.5], [1.0, 2.0]], dtype=torch.bfloat16)
    tensors = {
        name + "_packed": _checkpoint(codes),
        name + "_scale": scales,
        name + "_shape": torch.tensor(codes.shape),
    }
    save_file(tensors, tmp_path / "test.safetensors")
    index = dict.fromkeys(tensors, "test.safetensors")
    assert torch.equal(
        _read_draft_tensor(tmp_path, index, name + "_packed"), tensors[name + "_packed"]
    )
    assert torch.equal(_read_draft_tensor(tmp_path, index, name + "_scale"), scales)
    actual = _read_draft_tensor(tmp_path, index, name)
    assert torch.equal(actual, codes * scales.repeat_interleave(128, -1))


def test_private_draft_head_slots():
    cfg = SimpleNamespace(
        dfly_mtp_fusion="fuse012",
        dfly_has_own_lm_head=True,
        dfly_logit_correction_num_slots=7,
        dfly_block_size=8,
        dfly_sample_from_anchor=True,
        dfly_enable_logit_correction=True,
        dfly_enable_hidden_correction=False,
        quantization_config={
            "format": "mixed-precision",
            "quant_method": "compressed-tensors",
        },
    )
    assert draft_query_width(cfg, 7) == 7
    with pytest.raises(ValueError):
        draft_query_width(cfg, 8)
    cfg.quantization_config = None
    with pytest.raises(ValueError, match="shared LM head"):
        draft_query_width(cfg, 7)


@pytest.fixture
def flash_engine_config():
    from vllm.config import VllmConfig, set_current_vllm_config

    engine = VllmConfig()
    engine.model_config = SimpleNamespace(dtype=torch.bfloat16)
    with set_current_vllm_config(engine):
        yield engine


@pytest.fixture
def mixed_config(monkeypatch, request):
    from vllm_iluvatar.ilu_util import arch
    from vllm_iluvatar.model_executor.layers.quantization.compressed_tensors.compressed_tensors import (
        IluQuantConfig,
    )

    monkeypatch.setattr(arch, "cuda_arch", lambda: "ivcore11")
    a = dict(type="float", num_bits=8, dynamic=True, symmetric=True)
    fp8 = dict(
        format="float-quantized",
        weights=dict(
            type="float",
            num_bits=8,
            strategy="block",
            block_structure=[128, 128],
            symmetric=True,
        ),
        input_activations=dict(a, strategy="group", group_size=128),
    )
    experts = dict(
        format="pack-quantized",
        weights=dict(
            type="int", num_bits=4, strategy="group", group_size=128, symmetric=True
        ),
        input_activations=dict(
            a, type=getattr(request, "param", "float"), strategy="token"
        ),
    )
    return IluQuantConfig.from_config(
        dict(
            format="mixed-precision",
            quant_method="compressed-tensors",
            ignore=["model.layers.0.self_attn.q_b_proj"],
            config_groups=dict(
                linear_fp8=dict(
                    fp8, targets=[r"re:.*model\.layers\.\d+\.self_attn\.q_b_proj$"]
                ),
                moe_int4=dict(
                    experts,
                    targets=[
                        r"re:.*model\.layers\.\d+\.mlp\.experts\.\d+\.(?:gate_proj|up_proj|down_proj)$"
                    ],
                ),
                draft_fp8_block_dfly=dict(
                    fp8,
                    targets=[
                        r"re:.*model\.dfly_layers\.\d+\.mlp\.(?:gate_proj|up_proj)$"
                    ],
                    input_activations=dict(a, strategy="tensor"),
                    dfly_private_lm_head=dict(
                        fp8, targets=["model.dfly_layers.lm_head"]
                    ),
                ),
            ),
        )
    )


@pytest.mark.parametrize("mixed_config", ["float", "int"], indirect=True)
@pytest.mark.parametrize("device_arch", ["ivcore11", "ivcore30"])
def test_flash_registry_dispatch_and_isolation(
    mixed_config, flash_engine_config, monkeypatch, device_arch
):
    from copy import deepcopy
    from unittest.mock import MagicMock

    from vllm.model_executor.layers.fused_moe import RoutedExperts
    from vllm.model_executor.layers.linear import LinearBase, UnquantizedLinearMethod

    from vllm_iluvatar.model_executor.layers.quantization.backends.fp8.linear import (
        IluFp8LinearMethod,
    )
    from vllm_iluvatar.model_executor.layers.quantization.backends.w4a8.packed_int4_moe import (
        IluPackedInt4Group128MoE,
    )
    from vllm_iluvatar.model_executor.layers.quantization.configs import native
    from vllm_iluvatar.models.hy_v4_flash.quantization import flash_quant_config

    monkeypatch.setattr(
        native,
        "native_linear_backend",
        lambda: pytest.fail("Unexpected Native dispatch"),
    )
    monkeypatch.setattr("vllm_iluvatar.ilu_util.arch.cuda_arch", lambda: device_arch)
    before = deepcopy(vars(mixed_config))
    local = flash_quant_config(None, mixed_config)
    linear = MagicMock(spec=LinearBase)
    linear.params_dtype = torch.bfloat16
    moe = MagicMock(spec=RoutedExperts)
    moe.moe_config = SimpleNamespace()
    assert local.get_quant_method.__func__ is type(mixed_config).get_quant_method
    for name, expected in (
        ("model.layers.0.self_attn.q_b_proj", UnquantizedLinearMethod),
        ("language_model.model.layers.1.self_attn.q_b_proj", IluFp8LinearMethod),
        ("model.layers.1.mlp.shared_experts.down_proj", UnquantizedLinearMethod),
        ("model.dfly_layers.0.mlp.gate_up_proj", IluFp8LinearMethod),
        ("model.dfly_layers.lm_head", IluFp8LinearMethod),
        ("model.layers.1.self_attn.kv_b_proj", UnquantizedLinearMethod),
    ):
        for _ in range(2):
            method = local.get_quant_method(linear, name)
            assert type(method) is expected
            if expected is IluFp8LinearMethod:
                assert method.quant_config.weight_block_size == [128, 128]
                assert method.quant_config.activation_scheme == "dynamic"
                assert method.quant_config.is_checkpoint_fp8_serialized
    for suffix in ("experts", "experts.routed_experts"):
        method = local.get_quant_method(moe, "model.layers.1.mlp." + suffix)
        assert isinstance(method, IluPackedInt4Group128MoE)
        assert method._select_compute().name == (
            "ixmm_w4a8" if device_arch == "ivcore30" else "ixinfer_w4a8_nn_v1"
        )
        assert method.selection.group_size == 128
    assert before == vars(mixed_config)
    assert not mixed_config.auto_select_methods
    assert isinstance(
        mixed_config.get_quant_method(linear, "model.layers.0.self_attn.q_b_proj"),
        UnquantizedLinearMethod,
    )


@pytest.mark.parametrize(
    "experts,key,field,value",
    [
        (True, None, "weights", None),
        (True, "weights", "dynamic", True),
        (True, "weights", "actorder", "static"),
        (True, "weights", "type", "float"),
        (True, "weights", "num_bits", 8),
        (True, "weights", "strategy", "channel"),
        (True, "weights", "group_size", 64),
        (True, None, "input_activations", None),
        (True, None, "output_activations", {"num_bits": 8}),
        (False, None, "output_activations", {}),
        (False, "weights", "type", "int"),
        (False, "weights", "num_bits", 4),
        (False, "weights", "strategy", "group"),
        (False, "input_activations", "strategy", "token"),
        (True, "weights", "symmetric", False),
        (True, "input_activations", "strategy", "tensor"),
        (True, "input_activations", "type", "unknown"),
        (True, "input_activations", "num_bits", 4),
        (True, "input_activations", "dynamic", False),
        (True, "input_activations", "symmetric", False),
        (False, "input_activations", "type", "int"),
        (True, None, "format", "int-quantized"),
        (False, "weights", "block_structure", [32, 32]),
        (False, "input_activations", "dynamic", False),
        (False, "input_activations", "group_size", 32),
        (False, None, "format", "pack-quantized"),
    ],
)
def test_reject_incompatible_specs(mixed_config, experts, key, field, value):
    from unittest.mock import MagicMock

    from vllm.model_executor.layers.fused_moe import RoutedExperts
    from vllm.model_executor.layers.linear import LinearBase

    layer = MagicMock(spec=RoutedExperts if experts else LinearBase)
    schemes = list(mixed_config.target_scheme_map.values())
    scheme = schemes[int(experts)]
    if key:
        scheme[key] = scheme[key].model_copy(update={field: value})
    else:
        scheme[field] = value
    mixed_config.auto_select_methods = True
    prefix = "model.layers.1." + ("mlp.experts" if experts else "self_attn.q_b_proj")
    with pytest.raises(NotImplementedError) as exc:
        mixed_config.get_quant_method(layer, prefix)
    message = str(exc.value)
    assert f"layer_name={prefix!r}" in message
    for name, field_name in (
        ("weight_quant", "weights"),
        ("input_quant", "input_activations"),
        ("output_quant", "output_activations"),
        ("format", "format"),
    ):
        assert f"{name}={scheme.get(field_name)!r}" in message


def test_auto_moe_rejects_linear_fp8_scheme(mixed_config, monkeypatch):
    from unittest.mock import MagicMock

    from vllm.model_executor.layers.fused_moe import RoutedExperts

    mixed_config.auto_select_methods = True
    layer = MagicMock(spec=RoutedExperts)
    linear = next(iter(mixed_config.target_scheme_map.values()))
    monkeypatch.setattr(mixed_config, "get_scheme_dict", MagicMock(return_value=linear))
    with pytest.raises(NotImplementedError, match="No compressed-tensors compatible"):
        mixed_config.get_quant_method(layer, "model.layers.1.test")


@pytest.mark.parametrize("available", [False, True])
@pytest.mark.parametrize("device_arch", ["ivcore11", "ivcore30"])
def test_draft_group128_dispatch(mixed_config, monkeypatch, available, device_arch):
    from unittest.mock import MagicMock

    from ixformer.inference import _native
    from vllm.model_executor.layers.linear import LinearBase

    from vllm_iluvatar.ilu_util import arch
    from vllm_iluvatar.model_executor.layers.quantization.backends.w4a8.packed_int4_linear import (
        IluPackedInt4Group128LinearMethod,
    )
    from vllm_iluvatar.models.hy_v4_flash.quantization import (
        draft_quant_configs,
        flash_quant_config,
    )

    monkeypatch.setattr(arch, "cuda_arch", lambda: device_arch)
    ops = (
        SimpleNamespace(w4a8_gemm_group128_ixinfer=object())
        if available
        else SimpleNamespace()
    )
    monkeypatch.setattr(_native, "get_infer_ops", lambda: ops)
    groups = mixed_config.config["config_groups"]
    prefix = "model.dfly_layers.logit_correction."
    groups["draft_fp8_block_dfly"]["dfly_lc_proj"] = dict(
        groups["moe_int4"],
        targets=[prefix + p + "_proj" for p in ("gate", "up", "down", "out")],
    )
    local = flash_quant_config(None, mixed_config)
    draft, correction = draft_quant_configs(local, from_anchor=True)
    assert draft is local
    assert prefix + "out_proj" not in local.target_scheme_map
    if not available:
        assert correction is None
        return
    for proj in ("gate_up_proj", "down_proj", "out_proj"):
        method = correction.get_quant_method(MagicMock(spec=LinearBase), prefix + proj)
        assert isinstance(method, IluPackedInt4Group128LinearMethod)


@pytest.mark.parametrize("auto", [False, True])
def test_other_layer_delegates_without_scheme_lookup(mixed_config, monkeypatch, auto):
    from unittest.mock import MagicMock

    from vllm.model_executor.layers.quantization.compressed_tensors.compressed_tensors import (
        CompressedTensorsConfig,
    )

    mixed_config.auto_select_methods = auto
    layer = torch.nn.Identity()
    upstream = MagicMock(return_value=None)
    monkeypatch.setattr(CompressedTensorsConfig, "get_quant_method", upstream)
    lookup = MagicMock()
    monkeypatch.setattr(mixed_config, "get_scheme_dict", lookup)
    assert mixed_config.get_quant_method(layer, "other") is None
    upstream.assert_called_once_with(layer=layer, prefix="other")
    lookup.assert_not_called()


def test_missing_expert_scheme_reports_layer(mixed_config):
    from unittest.mock import MagicMock

    from vllm.model_executor.layers.fused_moe import RoutedExperts

    mixed_config.auto_select_methods = True
    mixed_config.target_scheme_map = {}
    with pytest.raises(
        NotImplementedError,
        match="layer_name='model.layers.1.mlp.experts', weight_quant=None",
    ):
        mixed_config.get_quant_method(
            MagicMock(spec=RoutedExperts), "model.layers.1.mlp.experts"
        )


def test_mixed_defaults_are_opt_in(mixed_config, monkeypatch):
    from unittest.mock import MagicMock

    from vllm.model_executor.layers.linear import LinearBase
    from vllm.model_executor.layers.quantization.compressed_tensors.compressed_tensors import (
        CompressedTensorsConfig,
    )

    from vllm_iluvatar.ilu_util import arch

    monkeypatch.setattr(arch, "cuda_arch", lambda: None)
    monkeypatch.setattr(
        CompressedTensorsConfig, "get_quant_method", lambda *a, **kw: "upstream"
    )
    linear = MagicMock(spec=LinearBase)
    prefix = "model.layers.1.self_attn.q_b_proj"
    assert mixed_config.get_quant_method(linear, prefix) == "upstream"
    mixed_config.auto_select_methods = True
    with pytest.raises(ValueError, match="ivcore11"):
        mixed_config.get_quant_method(linear, prefix)
    scheme = mixed_config.get_scheme_dict(linear, prefix)
    scheme["ilu_params"] = {"method": "explicit_missing_backend"}
    with pytest.raises(ValueError, match="explicit_missing_backend"):
        mixed_config.get_quant_method(linear, prefix)


@pytest.mark.parametrize("experts,auto", [(False, False), (True, False), (False, True)])
def test_explicit_registry_dispatch(mixed_config, monkeypatch, experts, auto):
    from unittest.mock import MagicMock

    from vllm.model_executor.layers.fused_moe import RoutedExperts
    from vllm.model_executor.layers.linear import LinearBase

    from vllm_iluvatar.model_executor.layers.quantization import IluvatarQuantRegistry

    layer = MagicMock(spec=RoutedExperts if experts else LinearBase)
    prefix = "model.layers.1." + (
        "mlp.experts.0.gate_proj" if experts else "self_attn.q_b_proj"
    )
    mixed_config.auto_select_methods = auto
    scheme = dict(mixed_config.get_scheme_dict(layer, prefix))
    if experts:
        prefix = "model.layers.1.mlp.experts"
    mixed_config.target_scheme_map = {prefix: scheme, **mixed_config.target_scheme_map}
    scheme["ilu_params"] = {"method": "test_explicit", "option": 42}
    constructor = MagicMock()
    monkeypatch.setitem(IluvatarQuantRegistry.methods, "test_explicit", constructor)
    args = (mixed_config, layer) if experts else (mixed_config,)
    for _ in range(2):
        assert mixed_config.get_quant_method(layer, prefix) is constructor.return_value
        constructor.assert_called_once_with(*args, {"option": 42})
        constructor.reset_mock()
    assert scheme["ilu_params"] == {"method": "test_explicit", "option": 42}


@pytest.mark.parametrize("suffix", ["experts", "experts.routed_experts"])
@pytest.mark.parametrize("proj", ["gate_proj", "up_proj", "down_proj"])
@pytest.mark.parametrize(
    "conflict",
    ["weights.group_size", "input_activations.type", "ilu_params.method", "missing"],
)
def test_fused_expert_conflict(mixed_config, suffix, proj, conflict):
    from copy import deepcopy
    from unittest.mock import MagicMock

    from vllm.model_executor.layers.fused_moe import RoutedExperts

    from vllm_iluvatar.models.hy_v4_flash.quantization import flash_quant_config

    local = flash_quant_config(None, mixed_config)
    layer = MagicMock(spec=RoutedExperts)
    base = "model.layers.1.mlp."
    prefix = base + "experts.0."
    scheme = local.get_scheme_dict(layer, prefix + "gate_proj")
    names = [prefix + p + "_proj" for p in ("gate", "up", "down")]
    local.target_scheme_map = {name: deepcopy(scheme) for name in names}
    name = prefix + proj
    changed = local.target_scheme_map[name]
    if conflict == "missing":
        del local.target_scheme_map[name]
    elif conflict == "ilu_params.method":
        changed["ilu_params"]["method"] = "other"
    else:
        key, field = conflict.split(".")
        changed[key] = changed[key].model_copy(
            update={field: 64 if key == "weights" else "int"}
        )
    # An explicit fused method must not hide inconsistent projection schemes.
    local.target_scheme_map[base + suffix] = dict(
        scheme, ilu_params={"method": "explicit_override"}
    )
    with pytest.raises(ValueError, match="MoE schemes differ") as exc:
        local.get_quant_method(layer, base + suffix)
    message = str(exc.value)
    assert name in message
    assert ("None" if conflict == "missing" else conflict) in message
    if conflict == "weights.group_size":
        assert "128" in message and "64" in message


@pytest.mark.parametrize("target", ["Linear", "projections", "fused_only"])
def test_mixed_experts_use_only_projection_schemes(
    mixed_config, target, flash_engine_config
):
    from unittest.mock import MagicMock

    from vllm.model_executor.layers.fused_moe import RoutedExperts

    from vllm_iluvatar.model_executor.layers.quantization.backends.w4a8.packed_int4_moe import (
        IluPackedInt4Group128MoE,
    )
    from vllm_iluvatar.models.hy_v4_flash.quantization import flash_quant_config

    layer = MagicMock(spec=RoutedExperts)
    layer.moe_config = SimpleNamespace()
    prefix = "model.layers.1.mlp.experts"
    scheme = mixed_config.get_scheme_dict(layer, prefix + ".0.gate_proj")
    if target == "Linear":
        mixed_config.target_scheme_map = {"Linear": scheme}
    elif target == "fused_only":
        mixed_config.target_scheme_map = {prefix: scheme}
    else:
        mixed_config.target_scheme_map[prefix] = dict(
            scheme, ilu_params={"method": "ignored_fused_method"}
        )
    local = flash_quant_config(None, mixed_config)
    if target == "fused_only":
        with pytest.raises(NotImplementedError, match="weight_quant=None"):
            local.get_quant_method(layer, prefix)
    else:
        assert isinstance(
            local.get_quant_method(layer, prefix), IluPackedInt4Group128MoE
        )
    assert "RoutedExperts" not in mixed_config.target_scheme_map


def test_expert_resolution_is_opt_in(mixed_config, monkeypatch):
    from unittest.mock import MagicMock

    from vllm.model_executor.layers.fused_moe import RoutedExperts
    from vllm.model_executor.layers.quantization.compressed_tensors.compressed_tensors import (
        CompressedTensorsConfig,
    )

    layer = MagicMock(spec=RoutedExperts)
    monkeypatch.setattr(
        CompressedTensorsConfig, "get_quant_method", lambda *a, **kw: "upstream"
    )
    monkeypatch.setattr(
        mixed_config,
        "_expert_scheme",
        lambda *a: pytest.fail("unexpected expert lookup"),
    )
    assert (
        mixed_config.get_quant_method(layer, "model.layers.1.mlp.experts") == "upstream"
    )


@pytest.mark.parametrize(
    "device_arch,mode",
    [
        ("ivcore11", "ixinfer_w4a8_nn_v2"),
        ("ivcore11", "ixinfer_w4a8_tn_v2"),
        ("ivcore30", "ixmm_fp4fp8"),
        ("ivcore30", "ixinfer_w4a8_nn_v1"),
    ],
)
def test_group128_rejects_incompatible_modes(device_arch, mode):
    from vllm_iluvatar.config.ilu_compute import select_four_bit_expert_compute
    from vllm_iluvatar.model_executor.layers.quantization.backends.w4a8.packed_int4_moe import (
        IluPackedInt4Group128MoE,
    )

    with pytest.raises(ValueError, match="group_size=128"):
        select_four_bit_expert_compute(
            device_arch,
            mode,
            source="Packed INT4",
            required_spec=IluPackedInt4Group128MoE.required_weight_spec,
        )


@pytest.mark.parametrize("k", [128, 384])
def test_ixinfer_group128_correction(monkeypatch, k):
    import ixformer.inference.functions as ops

    from vllm_iluvatar.model_executor.layers.quantization.backends.w4a8.packed_int4_linear import (
        IluPackedInt4Group128LinearMethod,
    )

    def reference(x, weight, xs, ws, *, format, version, group_size, output_dtype):
        assert (format, version, group_size) == ("NN", 1, 128)
        assert weight.shape == (k, 64) and ws.shape == (k // 128, 128)
        torch.testing.assert_close(ws, scales.T)
        halves = weight.reshape(k, 4, 16)
        values = torch.cat((halves << 4 >> 4, halves >> 4), dim=-1)
        logical = values.view(k // 32, 2, 16, 4, 2, 16).transpose(1, 4).reshape(k, 128)
        return (
            (x.float() @ (logical * ws.repeat_interleave(128, dim=0))) * xs[:, None]
        ).to(output_dtype)

    monkeypatch.setattr(ops, "w4a8", reference)
    monkeypatch.setattr(
        ops, "scaled_int8_quant", lambda x: (x.to(torch.int8), torch.ones(x.size(0)))
    )
    rng = torch.Generator().manual_seed(45)
    codes = torch.randint(-8, 8, (128, k), generator=rng)
    scales = torch.arange(1, k // 128 + 1).float().expand(128, -1).contiguous()
    layer = SimpleNamespace(weight_packed=_checkpoint(codes), weight_scale=scales)
    method = IluPackedInt4Group128LinearMethod()
    method.process_weights_after_loading(layer)
    x = torch.randint(-50, 51, (2, 3, k), generator=rng).bfloat16()
    expected = x.float() @ (codes * scales.repeat_interleave(128, dim=1)).T
    torch.testing.assert_close(
        method.apply(layer, x), expected.bfloat16(), rtol=0, atol=0
    )


@pytest.mark.parametrize("device_arch", ["ivcore11", "ivcore30"])
def test_ixmm_group128_expert_projections(
    monkeypatch, flash_engine_config, device_arch
):
    import ixformer.inference.functions as ops

    from vllm_iluvatar.model_executor.layers.fused_moe.experts.ilu_compute_backend import (
        MoEComputeConfig,
        MoEWeights,
        make_moe_compute,
    )
    from vllm_iluvatar.model_executor.layers.quantization.backends.w4a8.packed_int4_moe import (
        IluPackedInt4Group128MoE,
    )

    monkeypatch.setattr("vllm_iluvatar.ilu_util.arch.cuda_arch", lambda: device_arch)
    flash_engine_config.additional_config = {
        "ilu_compute": {"schema_version": 1, "moe": {"mode": "ixmm_w4a8_nn"}}
    }
    layer = SimpleNamespace(moe_config=SimpleNamespace())
    method = IluPackedInt4Group128MoE(None, layer, {})
    assert method._select_compute().name == "ixmm_w4a8"
    config = MoEComputeConfig(1536, 1536, 64, 512, ep_size=8)
    backend = make_moe_compute(config, method.selection)
    with torch.device("meta"):
        weights = MoEWeights(
            backend.weight_spec,
            torch.empty(64, 1536, 1536, dtype=torch.int8),
            torch.empty(64, 12, 3072),
            torch.empty(64, 1536, 768, dtype=torch.int8),
            torch.empty(64, 12, 1536),
        )
    backend.validate_weights(weights)
    assert backend.ixmm_nn_support_error(weights) is not None
    layout = torch.empty(64, 2, dtype=torch.int32, device="meta")
    for prefix in ("w13", "w2"):

        def check(prefix=prefix, **args):
            assert args["weight_scale"] is getattr(weights, prefix + "_weight_scale")
            assert args["group_size"] == 128 and args["backend"] == "ixmm"
            assert args["group_layout"] is layout
            return args["output"]

        monkeypatch.setattr(ops, "moe_w4a8_group_gemm_ixmm", check)
        n = 3072 if prefix == "w13" else 1536
        with torch.device("meta"):
            output = torch.empty(8, n, dtype=torch.bfloat16)
            x = torch.empty(8, 1536, dtype=torch.int8)
            assert (
                backend.gemm(weights, x, torch.ones(8), prefix, layout, output)
                is output
            )
