# SPDX-License-Identifier: Apache-2.0
"""CPU checks for official Qwen4 BF16 load-time quantization.

No GPU and no checkpoint write. The official config directory is read only.
Layer choice lives in the runtime-quant example, not in a Qwen4 quant class.
"""

import copy
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
import yaml
from transformers.models.auto.configuration_auto import CONFIG_MAPPING
from vllm.config import set_current_vllm_config
from vllm.model_executor.layers.fused_moe import RoutedExperts
from vllm.model_executor.layers.linear import LinearBase, UnquantizedLinearMethod
from vllm.transformers_utils.config import _CONFIG_REGISTRY, get_config

from vllm_iluvatar.config import ilu_compute
from vllm_iluvatar.config.ilu_compute import _EXPERT_DEFAULTS
from vllm_iluvatar.model_executor.layers.quantization.backends.native.linear import (
    IluNativeW8A8Int8LinearMethod,
)
from vllm_iluvatar.model_executor.layers.quantization.backends.native.moe import (
    IluNativeToW4A8MoEMethod,
    _pack_weight,
)
from vllm_iluvatar.model_executor.layers.quantization.configs.native import (
    IluNativeQuantConfig,
    native_quant_config,
)
from vllm_iluvatar.model_executor.layers.quantization.ilu_runtime.base_config import (
    IluRuntimeQuantBaseConfig,
)
from vllm_iluvatar.model_executor.layers.quantization.ilu_runtime.linear.native_to_w8a8 import (
    IluNativeToW8A8Int8OnlineLinearMethod,
)
from vllm_iluvatar.model_executor.layers.quantization.ilu_runtime.registry import (
    IluvatarQuantRegistry,
)
from vllm_iluvatar.models.qwen4_exp.config import (
    Qwen4ExpConfig,
    Qwen4ExpTextConfig,
    Qwen4ExpVisionConfig,
    Qwen4MoeConfig,
    Qwen4MoeTextConfig,
)

OFFICIAL_CONFIG = "/home/data/nlp/Qwen4-35B-A3B"
_POLICY_YAML = (
    Path(__file__).resolve().parents[3]
    / "examples"
    / "iluvatar-runtime-quant"
    / "Qwen"
    / "Qwen4-35B-A3B"
    / "w4a8-tn-inline.yaml"
)

# Full-attention qkv/o and shared-expert gate/up/down, fused and unfused.
_W8A8_PREFIXES = (
    "model.layers.3.self_attn.qkv_proj",
    "model.layers.3.self_attn.q_proj",
    "model.layers.3.self_attn.k_proj",
    "model.layers.3.self_attn.v_proj",
    "model.layers.3.self_attn.o_proj",
    "language_model.model.layers.0.self_attn.qkv_proj",
    "mtp.layers.40.self_attn.o_proj",
    "model.layers.1.mlp.shared_expert.gate_up_proj",
    "model.layers.1.mlp.shared_expert.gate_proj",
    "model.layers.1.mlp.shared_expert.up_proj",
    "model.layers.1.mlp.shared_expert.down_proj",
    "mtp.layers.40.mlp.shared_expert.down_proj",
)

# Not in the policy targets: linear attention, indexer, PLE projections, and
# the other linears that stay BF16 under --quantization ilu_runtime.
_BF16_PREFIXES = (
    "model.layers.0.linear_attn.in_proj_qkvz",
    "model.layers.0.linear_attn.in_proj_ba",
    "model.layers.0.linear_attn.out_proj",
    "model.layers.0.linear_attn.conv1d",
    "model.layers.3.self_attn.indexer.index_qk_proj",
    "model.layers.1.ple.key_proj",
    "model.layers.1.ple.value_proj",
    "model.layers.1.mlp.gate",
    "model.layers.1.mlp.shared_expert_gate",
    "model.layers.0.mlp.gate_up_proj",
    "model.layers.0.mlp.down_proj",
    "model.layers.0.attn_hyper_connection.input_mix_weight_down_block_inject",
    "model.embed_tokens",
    "lm_head",
    "mtp.fc_embedding",
    "mtp.fc_hidden",
    "model.layers.0.input_layernorm",
)

_EXPERT_PREFIXES = (
    "model.layers.0.mlp.experts",
    "model.layers.0.mlp.experts.routed_experts",
    "mtp.layers.40.mlp.experts",
)


def _policy_additional() -> dict:
    loaded = yaml.safe_load(_POLICY_YAML.read_text())
    return copy.deepcopy(loaded["additional-config"])


def _patch_ivcore11(monkeypatch) -> None:
    monkeypatch.setattr(
        "vllm_iluvatar.ilu_util.arch.is_ivcore11", lambda: True, raising=False
    )
    monkeypatch.setattr(
        "vllm_iluvatar.model_executor.layers.quantization.capabilities.cuda_arch",
        lambda: "ivcore11",
        raising=False,
    )


def _qwen4_model_config(**overrides):
    config = SimpleNamespace(
        quantization=None,
        dtype=torch.bfloat16,
        hf_config=SimpleNamespace(
            model_type="qwen4_moe",
            architectures=["Qwen4MoeForConditionalGeneration"],
            text_config=SimpleNamespace(model_type="qwen4_moe_text"),
        ),
        hf_text_config=SimpleNamespace(model_type="qwen4_moe_text"),
        architectures=["Qwen4MoeForConditionalGeneration"],
    )
    for name, value in overrides.items():
        setattr(config, name, value)
    return config


def _native_vllm_config(model_config, additional=None):
    return SimpleNamespace(
        model_config=model_config,
        quant_config=None,
        additional_config={} if additional is None else additional,
        load_config=SimpleNamespace(load_format="auto"),
    )


def _runtime_vllm_config(additional, model_type="qwen4_moe_text"):
    # CUDA_VISIBLE_DEVICES=-1 cannot construct VllmConfig (device inference).
    # The readers under test only need additional_config and model_config.
    return SimpleNamespace(
        model_config=SimpleNamespace(
            hf_text_config=SimpleNamespace(model_type=model_type),
            dtype=torch.bfloat16,
            quantization="ilu_runtime",
        ),
        additional_config=additional,
        quant_config=None,
        load_config=SimpleNamespace(load_format="auto"),
        kernel_config=SimpleNamespace(linear_backend="auto"),
    )


def _layer(cls, params_dtype, **attrs):
    layer = cls.__new__(cls)
    torch.nn.Module.__init__(layer)
    layer.params_dtype = params_dtype
    for name, value in attrs.items():
        setattr(layer, name, value)
    return layer


def _dispatch(additional, layer, prefix, model_type="qwen4_moe_text"):
    config = IluRuntimeQuantBaseConfig()
    with set_current_vllm_config(_runtime_vllm_config(additional, model_type)):
        return config.get_quant_method(layer, prefix)


def test_official_config_resolves_to_qwen4_exp_classes() -> None:
    from transformers import AutoConfig

    loaded = get_config(OFFICIAL_CONFIG, trust_remote_code=False)
    text = loaded.get_text_config()

    assert isinstance(loaded, Qwen4ExpConfig)
    assert isinstance(loaded, Qwen4MoeConfig)
    assert isinstance(text, Qwen4ExpTextConfig)
    assert isinstance(text, Qwen4MoeTextConfig)
    assert isinstance(loaded.vision_config, Qwen4ExpVisionConfig)
    assert loaded.model_type == "qwen4_moe"
    assert text.model_type == "qwen4_moe_text"
    assert loaded.architectures == ["Qwen4MoeForConditionalGeneration"]
    assert text.num_hidden_layers == 40
    assert text.mtp_num_hidden_layers == 1
    assert text.num_key_value_heads == 2
    assert text.head_dim == 256
    assert _CONFIG_REGISTRY["qwen4_moe"] is Qwen4MoeConfig
    assert _CONFIG_REGISTRY["qwen4_moe_text"] is Qwen4MoeTextConfig
    assert _CONFIG_REGISTRY["qwen4_exp"] is Qwen4ExpConfig
    assert AutoConfig.for_model("qwen4_moe").__class__ is Qwen4MoeConfig
    # Renamed checkpoints must keep their own model_type on the base class.
    assert Qwen4ExpConfig.model_type == "qwen4_exp"
    assert Qwen4ExpTextConfig.model_type == "qwen4_exp_text"

    policy = _policy_additional()
    assert text.model_type in policy["ilu_quant"]["applies_to"]["model_types"]
    assert "ilu_runtime" in policy["ilu_quant"]["applies_to"]["quant_methods"]


def test_qwen4_moe_vision_is_not_registered() -> None:
    assert "qwen4_moe_vision" not in _CONFIG_REGISTRY
    assert "qwen4_moe_vision" not in CONFIG_MAPPING._extra_content
    assert "qwen4_moe_vision" not in CONFIG_MAPPING._mapping


def test_official_architecture_uses_the_existing_conditional_generation_class() -> None:
    from vllm import ModelRegistry

    from vllm_iluvatar.models.qwen4_exp import model as model_hook

    model_hook.register_model()
    registered = ModelRegistry.models["Qwen4MoeForConditionalGeneration"]
    same = ModelRegistry.models["Qwen4ExpForConditionalGeneration"]
    assert registered.module_name == same.module_name
    assert registered.class_name == same.class_name == "Qwen4ExpForConditionalGeneration"


def test_policy_yaml_is_the_selective_runtime_quant_example() -> None:
    assert _POLICY_YAML.parts[-4:] == (
        "iluvatar-runtime-quant",
        "Qwen",
        "Qwen4-35B-A3B",
        "w4a8-tn-inline.yaml",
    )
    assert "bi150" not in _POLICY_YAML.name
    policy = _policy_additional()
    assert policy["ilu_compute"]["moe"]["mode"] == "ixinfer_w4a8_tn_v2"
    assert policy["ilu_compute"]["ple"]["backend"] == "int8"
    assert "native_backend" not in policy["ilu_compute"].get("linear", {})
    assert (
        IluvatarQuantRegistry.get_method("IluNativeToW4A8MoEMethod")
        is IluNativeToW4A8MoEMethod
    )
    assert callable(IluNativeToW4A8MoEMethod.from_ilu_runtime_config)


def test_omitted_ilu_compute_keeps_global_native_defaults(monkeypatch) -> None:
    """No Qwen4 whitelist and no TN rewrite when ilu_compute is omitted."""
    _patch_ivcore11(monkeypatch)
    assert _EXPERT_DEFAULTS["ivcore11"] == "ixinfer_w4a8_nn_v2"
    qwen4 = native_quant_config(_native_vllm_config(_qwen4_model_config()))
    other = native_quant_config(
        _native_vllm_config(
            SimpleNamespace(
                quantization=None,
                dtype=torch.bfloat16,
                hf_config=None,
                architectures=["LlamaForCausalLM"],
            )
        )
    )
    assert type(qwen4) is IluNativeQuantConfig
    assert type(other) is IluNativeQuantConfig
    assert native_quant_config(
        _native_vllm_config(_qwen4_model_config(quantization="ilu_runtime"))
    ) is None
    assert native_quant_config(
        _native_vllm_config(
            _qwen4_model_config(),
            additional={"ilu_quant": {"source": "inline"}},
        )
    ) is None

    with set_current_vllm_config(_runtime_vllm_config({})):
        for prefix in (
            "model.layers.0.linear_attn.in_proj_qkvz",
            "model.layers.3.self_attn.qkv_proj",
            "model.layers.1.ple.key_proj",
            "model.layers.3.self_attn.indexer.index_qk_proj",
            "model.layers.0.mlp.gate_up_proj",
        ):
            method = qwen4.get_quant_method(_layer(LinearBase, torch.bfloat16), prefix)
            assert type(method) is IluNativeW8A8Int8LinearMethod, prefix
        for prefix in (
            "model.layers.0.self_attn.kv_b_proj",
            "model.layers.0.self_attn.wo_a",
        ):
            method = qwen4.get_quant_method(_layer(LinearBase, torch.bfloat16), prefix)
            assert type(method) is UnquantizedLinearMethod, prefix
        expert = qwen4.get_quant_method(
            _layer(RoutedExperts, torch.bfloat16, moe_config=object()),
            "model.layers.0.mlp.experts",
        )
        assert isinstance(expert, IluNativeToW4A8MoEMethod)
        assert (expert.selection.name, expert.selection.layout) == (
            "ixinfer_w4a8",
            "NN",
        )
        assert ilu_compute.native_moe_compute().layout == "NN"


def test_explicit_policy_selects_tn_v2_and_only_its_targets(monkeypatch) -> None:
    _patch_ivcore11(monkeypatch)
    additional = _policy_additional()
    for prefix in _W8A8_PREFIXES:
        method = _dispatch(
            additional, _layer(LinearBase, torch.bfloat16), prefix
        )
        assert type(method) is IluNativeToW8A8Int8OnlineLinearMethod, prefix
    for prefix in _BF16_PREFIXES:
        method = _dispatch(
            additional, _layer(LinearBase, torch.bfloat16), prefix
        )
        assert type(method) is UnquantizedLinearMethod, prefix
    assert _dispatch(additional, SimpleNamespace(), "model.layers.0.input_layernorm") is None
    for prefix in _EXPERT_PREFIXES:
        method = _dispatch(
            additional,
            _layer(RoutedExperts, torch.bfloat16, moe_config=object()),
            prefix,
        )
        assert isinstance(method, IluNativeToW4A8MoEMethod), prefix
        assert (method.selection.name, method.selection.layout) == (
            "ixinfer_w4a8",
            "TN",
        )


def test_omitted_moe_mode_does_not_become_tn(monkeypatch) -> None:
    _patch_ivcore11(monkeypatch)
    additional = _policy_additional()
    additional["ilu_compute"]["moe"].pop("mode")
    with pytest.raises(ValueError, match="int4-packed-nn"):
        _dispatch(
            additional,
            _layer(RoutedExperts, torch.bfloat16, moe_config=object()),
            "model.layers.0.mlp.experts",
        )

    matched = _policy_additional()
    matched["ilu_compute"]["moe"].pop("mode")
    matched["ilu_quant"]["config_groups"]["qwen4_routed_experts_w4a8_tn"]["weights"][
        "target"
    ]["format"] = "int4-packed-nn"
    method = _dispatch(
        matched,
        _layer(RoutedExperts, torch.bfloat16, moe_config=object()),
        "model.layers.0.mlp.experts",
    )
    assert (method.selection.name, method.selection.layout) == ("ixinfer_w4a8", "NN")


def test_ilu_runtime_without_payload_or_disabled_errors(monkeypatch) -> None:
    _patch_ivcore11(monkeypatch)
    bare = IluRuntimeQuantBaseConfig()
    with (
        set_current_vllm_config(_runtime_vllm_config({})),
        pytest.raises(ValueError, match="requires additional_config.ilu_quant"),
    ):
        bare.get_quant_method(
            _layer(LinearBase, torch.bfloat16),
            "model.layers.3.self_attn.qkv_proj",
        )

    disabled = _policy_additional()
    disabled["ilu_quant"]["enabled"] = False
    with pytest.raises(ValueError, match="ilu_quant.enabled is false"):
        _dispatch(
            disabled,
            _layer(LinearBase, torch.bfloat16),
            "model.layers.3.self_attn.qkv_proj",
        )


@pytest.mark.parametrize(
    "reader",
    ["native_linear_backend", "native_moe_compute", "native_ple_backend"],
)
def test_unknown_ilu_compute_field_is_rejected(monkeypatch, reader) -> None:
    _patch_ivcore11(monkeypatch)
    additional = _policy_additional()
    additional["ilu_compute"]["qwen4_layers"] = ["self_attn.qkv_proj"]
    with (
        set_current_vllm_config(_runtime_vllm_config(additional)),
        pytest.raises(ValueError, match="Unknown ilu_compute field"),
    ):
        getattr(ilu_compute, reader)()


def test_unknown_ilu_compute_field_fails_when_the_expert_method_is_built(
    monkeypatch,
) -> None:
    _patch_ivcore11(monkeypatch)
    additional = _policy_additional()
    additional["ilu_compute"]["moe"]["whitelist"] = ["experts"]
    with pytest.raises(ValueError, match="Invalid ilu_compute.moe fields"):
        _dispatch(
            additional,
            _layer(RoutedExperts, torch.bfloat16, moe_config=object()),
            "model.layers.0.mlp.experts",
        )


def test_ilu_compute_schema_version_must_be_1(monkeypatch) -> None:
    _patch_ivcore11(monkeypatch)
    additional = _policy_additional()
    additional["ilu_compute"]["schema_version"] = 2
    with (
        set_current_vllm_config(_runtime_vllm_config(additional)),
        pytest.raises(ValueError, match="schema_version"),
    ):
        ilu_compute.native_moe_compute()
    with pytest.raises(ValueError, match="schema_version"):
        _dispatch(
            additional,
            _layer(RoutedExperts, torch.bfloat16, moe_config=object()),
            "model.layers.0.mlp.experts",
        )


def test_runtime_quant_still_quantizes_qwen4_ple_and_not_other_configs(
    monkeypatch,
) -> None:
    from vllm_iluvatar.models.qwen4_exp import ple as ple_module
    from vllm_iluvatar.models.qwen4_exp.ple import Qwen4ExpNGramEmbedding

    monkeypatch.setattr(ple_module, "get_tensor_model_parallel_rank", lambda: 0)
    monkeypatch.setattr(ple_module, "get_tensor_model_parallel_world_size", lambda: 1)

    def _embed(quant_config, ple):
        monkeypatch.setattr(
            ilu_compute,
            "get_current_vllm_config",
            lambda: SimpleNamespace(
                additional_config={"ilu_compute": {"ple": ple}},
            ),
        )
        text = SimpleNamespace(
            ngram_size=3,
            heads_per_ngram=1,
            eos_token_id=3,
            vocab_size=4,
            split_ngram_parts=2,
            ngram_vocab_size_base=11,
            make_ngram_vocab_size_divisible_by=1,
        )
        return Qwen4ExpNGramEmbedding(
            text,
            4,
            0,
            8,
            1,
            "ple",
            quant_config=quant_config,
            params_dtype=torch.bfloat16,
        )

    runtime = _embed(IluRuntimeQuantBaseConfig(), {"backend": "int8"})
    assert runtime.quantize_ngram_at_load is True
    assert runtime.ngram_embedding.weight.dtype == torch.int8

    original = _embed(IluRuntimeQuantBaseConfig(), {"backend": "original"})
    assert original.quantize_ngram_at_load is False
    assert original.ngram_embedding.weight.dtype == torch.bfloat16

    native = _embed(IluNativeQuantConfig(), {})
    assert native.quantize_ngram_at_load is True

    class _Foreign:
        def get_name(self):
            return "fp8"

    foreign = _embed(_Foreign(), {"backend": "int8"})
    assert foreign.quantize_ngram_at_load is False


def test_qwen4_native_quant_module_is_gone() -> None:
    import importlib.util

    assert importlib.util.find_spec("vllm_iluvatar.models.qwen4_exp.native_quant") is None


def test_mtp_remap_accepts_layers_0_and_layers_40() -> None:
    from vllm.model_executor.models.utils import AutoWeightsLoader, extract_layer_index

    from vllm_iluvatar.models.qwen4_exp.mtp import (
        _remap_mtp_weight_name,
        mtp_draft_layer_key,
        mtp_draft_layer_prefix,
    )

    assert mtp_draft_layer_key(40, 0, 1) == "40"
    # QSA reads the construction prefix, which stays on the module key.
    assert extract_layer_index(mtp_draft_layer_prefix("mtp", 40, 0)) == 40

    kwargs = {"num_hidden_layers": 40, "num_mtp_layers": 1}
    official = _remap_mtp_weight_name("mtp.layers.0.self_attn.q_proj.weight", **kwargs)
    qmtp = _remap_mtp_weight_name("mtp.layers.40.self_attn.q_proj.weight", **kwargs)
    assert official == qmtp == "model.layers.40.self_attn.q_proj.weight"
    assert (
        _remap_mtp_weight_name("mtp.fc_embedding.weight", **kwargs)
        == "model.fc_embedding.weight"
    )
    assert (
        _remap_mtp_weight_name("mtp.fc_hidden.weight", **kwargs)
        == "model.fc_hidden.weight"
    )
    assert (
        _remap_mtp_weight_name(
            "model.language_model.mtp.layers.0.mlp.experts.down_proj", **kwargs
        )
        == "model.layers.40.mlp.experts.down_proj"
    )

    class _Leaf(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.weight = torch.nn.Parameter(torch.zeros(2))

    class _Draft(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.layers = torch.nn.ModuleDict({"40": _Leaf()})

    class _Root(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.model = _Draft()

    for disk_name, value in (("mtp.layers.0.weight", 3.0), ("mtp.layers.40.weight", 5.0)):
        root = _Root()
        mapped = _remap_mtp_weight_name(disk_name, **kwargs)
        loaded = AutoWeightsLoader(root).load_weights(
            [(mapped, torch.full((2,), value))]
        )
        assert loaded == {"model.layers.40.weight"}
        assert torch.equal(root.model.layers["40"].weight.detach(), torch.full((2,), value))


def _offline_tn_v2(weight: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """``stream_pack_int4_moe`` TN v2, group_size -1, symmetric, row scale.

    This is the pure-torch body of ``quant_int4_moe`` + ``quant_repack_int4``
    version 2 / format TN. Gate/up ``packed=true`` is the caller splitting on N
    and concatenating; down ``packed=false`` is one call on the whole matrix.
    """
    value = weight.float()
    abs_max = value.abs().amax(dim=-1, keepdim=True)
    scale = abs_max / 127.0
    scale = torch.where(scale > 0, scale, torch.ones_like(scale))
    q8 = torch.round(value / scale).clamp(-127, 127).to(torch.int8)
    out = torch.round(q8.unsqueeze(0).float() / 18).clamp(-8, 7).to(torch.int8)
    _experts, rows, cols = out.shape
    grouped = out.view(1, rows, cols // 32, 32)
    packed = grouped.new_empty(1, rows, cols // 32, 16)
    for index in range(16):
        low_value = grouped[:, :, :, index]
        high_value = grouped[:, :, :, index + 16]
        sign = (low_value < 0).to(torch.int8)
        low = sign * 8 + (low_value & 0x07)
        high = high_value << 4
        packed[:, :, :, index] = high + low
    return packed.view(rows, cols // 2), scale.contiguous().view(1, -1)


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
def test_native_tn_v2_pack_matches_offline_recipe(dtype: torch.dtype) -> None:
    generator = torch.Generator().manual_seed(7)
    hidden, intermediate = 64, 32
    gate = torch.randn(intermediate, hidden, dtype=dtype, generator=generator)
    up = torch.randn(intermediate, hidden, dtype=dtype, generator=generator)
    down = torch.randn(hidden, intermediate, dtype=dtype, generator=generator)
    # A zero row must take the unit scale, matching the offline quantizer.
    gate[0].zero_()

    gate_pack, gate_scale = _pack_weight(gate, "TN")
    up_pack, up_scale = _pack_weight(up, "TN")
    down_pack, down_scale = _pack_weight(down, "TN")
    offline_gate, offline_gate_scale = _offline_tn_v2(gate)
    offline_up, offline_up_scale = _offline_tn_v2(up)
    offline_down, offline_down_scale = _offline_tn_v2(down)

    assert torch.equal(gate_pack, offline_gate)
    assert torch.equal(up_pack, offline_up)
    assert torch.equal(down_pack, offline_down)
    assert torch.equal(gate_scale, offline_gate_scale)
    assert torch.equal(up_scale, offline_up_scale)
    assert torch.equal(down_scale, offline_down_scale)

    # gate_up packed=true, chunk_dim=-2, TN concat on N. down is not split.
    fused_pack, fused_scale = _pack_weight(torch.cat((gate, up), dim=0), "TN")
    assert torch.equal(torch.cat((gate_pack, up_pack), dim=0), fused_pack)
    assert torch.equal(torch.cat((gate_scale, up_scale), dim=1), fused_scale)
    assert down_pack.shape == (hidden, intermediate // 2)
    assert down_scale.shape == (1, hidden)
    assert gate_scale.shape == (1, intermediate)
