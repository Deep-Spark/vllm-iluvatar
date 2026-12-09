# SPDX-License-Identifier: Apache-2.0
"""CPU checks for official Qwen4 BF16 config names and MTP weight mapping.

No GPU and no machine-local checkpoint. Official names are loaded from a
config written in the test tmp dir.
"""

import torch
from transformers.models.auto.configuration_auto import CONFIG_MAPPING
from vllm.transformers_utils.config import _CONFIG_REGISTRY, get_config

from vllm_iluvatar.models.qwen4_exp.config import (
    Qwen4ExpConfig,
    Qwen4ExpTextConfig,
    Qwen4ExpVisionConfig,
    Qwen4MoeConfig,
    Qwen4MoeTextConfig,
)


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


def test_mtp_quant_exclusions_remap_layers_0_to_layers_40() -> None:
    """FP8 ignore lists ``mtp.layers.0.*``; draft builds ``mtp.layers.40.*``."""
    from types import SimpleNamespace

    from vllm_iluvatar.models.qwen4_exp.mtp import _remap_mtp_quant_exclusions

    cfg = SimpleNamespace(
        ignored_layers=[
            "mtp.layers.0.self_attn.q_proj",
            "mtp.layers.0.self_attn.k_proj",
            "mtp.layers.0.self_attn.v_proj",
            "mtp.layers.0.self_attn.o_proj",
            "mtp.fc_embedding",
        ]
    )
    out = _remap_mtp_quant_exclusions(
        cfg,  # type: ignore[arg-type]
        num_hidden_layers=40,
        num_mtp_layers=1,
        draft_prefix="mtp",
    )
    assert out is not cfg
    ignored = set(out.ignored_layers)
    assert "mtp.layers.40.self_attn.q_proj" in ignored
    assert "mtp.layers.40.self_attn.qkv_proj" in ignored
    assert "mtp.layers.40.self_attn.o_proj" in ignored
    # Already-matching prefixes stay untouched.
    assert "mtp.fc_embedding" in ignored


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
