# SPDX-License-Identifier: Apache-2.0
"""CPU checks for official Qwen4 BF16 load-time quantization.

No GPU and no machine-local checkpoint. Official names are loaded from a
config written in the test tmp dir. Omitting ``--quantization`` on ivcore11
installs ``IluNativeQuantConfig``: NN v2 experts, W8A8 linears, and INT8 PLE.
The yaml name ``IluNativeToW4A8MoEMethod`` is not a registry method.
"""

from types import SimpleNamespace

import torch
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
)
from vllm_iluvatar.model_executor.layers.quantization.configs.native import (
    IluNativeQuantConfig,
    native_quant_config,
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


def _layer(cls, params_dtype, **attrs):
    layer = cls.__new__(cls)
    torch.nn.Module.__init__(layer)
    layer.params_dtype = params_dtype
    for name, value in attrs.items():
        setattr(layer, name, value)
    return layer


def test_official_config_resolves_to_qwen4_exp_classes(tmp_path) -> None:
    from transformers import AutoConfig

    # CI does not have /home/data/nlp/Qwen4-35B-A3B. The official names and
    # the nested unregistered vision type are what get_config must resolve.
    text_config = Qwen4MoeTextConfig(
        vocab_size=64,
        hidden_size=256,
        intermediate_size=512,
        num_hidden_layers=40,
        num_attention_heads=2,
        num_key_value_heads=2,
        head_dim=256,
        layer_types=["full_attention"] * 10 + ["linear_attention"] * 30,
        linear_num_key_heads=2,
        linear_num_value_heads=2,
        linear_key_head_dim=8,
        linear_value_head_dim=8,
        num_experts=0,
        hc_count=2,
        hc_lowrank=4,
        ple_layer_ids=[2],
        mtp_num_hidden_layers=1,
    )
    config = Qwen4MoeConfig(
        architectures=["Qwen4MoeForConditionalGeneration"],
        text_config=text_config,
    )
    config.to_json_file(tmp_path / "config.json", use_diff=False)
    saved = (tmp_path / "config.json").read_text()
    saved = saved.replace(
        '"model_type": "qwen4_exp"',
        '"model_type": "qwen4_moe_vision"',
        1,
    )
    (tmp_path / "config.json").write_text(saved)

    loaded = get_config(tmp_path, trust_remote_code=False)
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
    assert (
        registered.class_name == same.class_name == "Qwen4ExpForConditionalGeneration"
    )


def test_native_w4a8_moe_is_not_an_ilu_runtime_method() -> None:
    assert not hasattr(IluNativeToW4A8MoEMethod, "from_ilu_runtime_config")
    assert IluvatarQuantRegistry.get_method("IluNativeToW4A8MoEMethod") is None


def test_omitted_quantization_uses_native_nn_v2(monkeypatch) -> None:
    """No quantization flag: IluNativeQuantConfig, NN v2 MoE, W8A8 Linear."""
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
    assert (
        native_quant_config(
            _native_vllm_config(_qwen4_model_config(quantization="ilu_runtime"))
        )
        is None
    )
    assert (
        native_quant_config(
            _native_vllm_config(
                _qwen4_model_config(),
                additional={"ilu_quant": {"source": "inline"}},
            )
        )
        is None
    )

    with set_current_vllm_config(
        SimpleNamespace(
            model_config=SimpleNamespace(
                hf_text_config=SimpleNamespace(model_type="qwen4_moe_text"),
                dtype=torch.bfloat16,
                quantization=None,
            ),
            additional_config={},
            quant_config=None,
            load_config=SimpleNamespace(load_format="auto"),
            kernel_config=SimpleNamespace(linear_backend="auto"),
        )
    ):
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
        resolved = ilu_compute.native_moe_compute()
        assert resolved.layout == "NN"
        assert resolved.name == "ixinfer_w4a8"


def test_native_quant_quantizes_qwen4_ple_to_int8(monkeypatch) -> None:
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

    native = _embed(IluNativeQuantConfig(), {})
    assert native.quantize_ngram_at_load is True
    assert native.ngram_embedding.weight.dtype == torch.int8

    original = _embed(IluNativeQuantConfig(), {"backend": "original"})
    assert original.quantize_ngram_at_load is False
    assert original.ngram_embedding.weight.dtype == torch.bfloat16

    class _Foreign:
        def get_name(self):
            return "fp8"

    foreign = _embed(_Foreign(), {"backend": "int8"})
    assert foreign.quantize_ngram_at_load is False
    assert foreign.ngram_embedding.weight.dtype == torch.bfloat16


def test_qwen4_native_quant_module_is_gone() -> None:
    import importlib.util

    assert (
        importlib.util.find_spec("vllm_iluvatar.models.qwen4_exp.native_quant") is None
    )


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

    for disk_name, value in (
        ("mtp.layers.0.weight", 3.0),
        ("mtp.layers.40.weight", 5.0),
    ):
        root = _Root()
        mapped = _remap_mtp_weight_name(disk_name, **kwargs)
        loaded = AutoWeightsLoader(root).load_weights(
            [(mapped, torch.full((2,), value))]
        )
        assert loaded == {"model.layers.40.weight"}
        assert torch.equal(
            root.model.layers["40"].weight.detach(), torch.full((2,), value)
        )
