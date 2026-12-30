# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Qwen4Exp model configuration."""

from typing import Any, ClassVar, cast

from transformers import PretrainedConfig
from vllm.transformers_utils.configs.qwen3_5 import Qwen3_5VisionConfig
from vllm.transformers_utils.configs.qwen3_next import Qwen3NextConfig

_QSA_CONFIG_FIELDS = (
    "indexer_n_heads",
    "indexer_kv_heads",
    "indexer_head_dim",
    "indexer_budget",
    "indexer_compress_ratio",
)

# Connectors that copy the packed GDN PLE window (Pull via aligned keep
# rounding, Push/Mooncake via multi-state Mamba aux regions + QSA tail carry).
_QWEN4_PD_CONNECTORS = (
    "IluNixlConnector",
    "IluNixlPullConnector",
    "IluNixlPushConnector",
    "IluMooncakeStoreConnector",
)


def _strip_mrope(*rope_dicts: dict[str, Any] | None) -> None:
    """Drop the M-RoPE fields so positions stay one-dimensional.

    The checkpoint carries ``mrope_section`` for the vision tower, and in tree
    ``Qwen3_5ForCausalLMConfig`` removed it from ``MODELS_CONFIG_MAP``. This
    port is language-model-only -- the vision tower is not implemented, and QSA
    derives a group's RoPE position arithmetically, which only holds for 1D
    positions (``QSAIndexer.__init__`` refuses to build otherwise). Stripping
    the fields on the config itself keeps ``ModelConfig.uses_mrope`` false
    everywhere without needing a hook in vLLM.
    """
    for rope in rope_dicts:
        if isinstance(rope, dict):
            rope.pop("mrope_section", None)
            rope.pop("mrope_interleaved", None)


class Qwen4ExpVisionConfig(Qwen3_5VisionConfig):
    model_type = "qwen4_exp"
    base_config_key = "vision_config"


class Qwen4ExpTextConfig(Qwen3NextConfig):
    model_type = "qwen4_exp_text"
    base_config_key = "text_config"
    keys_to_ignore_at_inference = ["past_key_values"]

    def __init__(
        self,
        hc_count: int = 4,
        hc_lowrank: int = 320,
        ple_layer_ids: list[int] | None = None,
        ple_embed_dim: int | None = None,
        ple_conv_kernel_size: int = 4,
        ngram_size: int = 3,
        heads_per_ngram: int = 8,
        ngram_vocab_size_base: int = 20_000_000,
        make_ngram_vocab_size_divisible_by: int = 128,
        output_gate_type: str = "sigmoid",
        rope_parameters: dict[str, Any] | None = None,
        layer_types: list[str] | None = None,
        **kwargs: Any,
    ) -> None:
        if hc_count <= 1:
            raise ValueError(f"Qwen4Exp requires hc_count > 1, got {hc_count}.")

        if rope_parameters is not None:
            if kwargs.get("rope_scaling") is None:
                kwargs["rope_scaling"] = rope_parameters
            if kwargs.get("rope_theta") is None and "rope_theta" in rope_parameters:
                kwargs["rope_theta"] = rope_parameters["rope_theta"]
            if (
                kwargs.get("partial_rotary_factor") is None
                and "partial_rotary_factor" in rope_parameters
            ):
                kwargs["partial_rotary_factor"] = rope_parameters[
                    "partial_rotary_factor"
                ]

        rope_scaling = kwargs.get("rope_scaling")
        rope_theta = kwargs.get("rope_theta", 10_000.0)
        super().__init__(layer_types=layer_types, **kwargs)

        normalized_rope_parameters = self.rope_parameters
        self.rope_scaling = (
            rope_scaling or rope_parameters or normalized_rope_parameters
        )
        self.rope_parameters = rope_parameters or normalized_rope_parameters
        self.rope_theta = rope_theta
        _strip_mrope(self.rope_scaling, self.rope_parameters)

        self.hc_count = hc_count
        self.hc_lowrank = hc_lowrank
        self.ple_layer_ids = ple_layer_ids or []
        self.ple_embed_dim = (
            self.hidden_size if ple_embed_dim is None else ple_embed_dim
        )
        self.ple_conv_kernel_size = ple_conv_kernel_size
        self.ngram_size = ngram_size
        self.heads_per_ngram = heads_per_ngram
        self.ngram_vocab_size_base = ngram_vocab_size_base
        self.make_ngram_vocab_size_divisible_by = make_ngram_vocab_size_divisible_by
        self.output_gate_type = output_gate_type

        self._validate_ple_config()
        self._validate_ple_layer_ids()
        self._validate_qsa_config()

    def _validate_ple_config(self) -> None:
        if self.hc_lowrank <= 0:
            raise ValueError(f"hc_lowrank must be positive, got {self.hc_lowrank}")
        if self.ngram_size < 2:
            raise ValueError(f"ngram_size must be >= 2, got {self.ngram_size}")
        if self.heads_per_ngram <= 0:
            raise ValueError(
                f"heads_per_ngram must be positive, got {self.heads_per_ngram}"
            )
        if self.ple_embed_dim <= 0:
            raise ValueError(
                f"ple_embed_dim must be positive, got {self.ple_embed_dim}"
            )
        ngram_heads = (self.ngram_size - 1) * self.heads_per_ngram
        if self.ple_embed_dim % ngram_heads:
            raise ValueError(
                "ple_embed_dim must be divisible by total ngram heads: "
                f"{self.ple_embed_dim} % {ngram_heads} != 0"
            )
        if self.ple_conv_kernel_size <= 0:
            raise ValueError(
                "ple_conv_kernel_size must be positive, got "
                f"{self.ple_conv_kernel_size}"
            )
        if self.ngram_vocab_size_base <= 0:
            raise ValueError("ngram_vocab_size_base must be positive")
        if self.make_ngram_vocab_size_divisible_by <= 0:
            raise ValueError("make_ngram_vocab_size_divisible_by must be positive")

    def _validate_ple_layer_ids(self) -> None:
        invalid = [
            layer_id
            for layer_id in self.ple_layer_ids
            if not 1 <= int(layer_id) <= self.num_hidden_layers
        ]
        if invalid:
            raise ValueError(
                "ple_layer_ids are 1-based and must refer to an existing layer; "
                f"got {invalid} for {self.num_hidden_layers} layers"
            )

    def _validate_qsa_config(self) -> None:
        configured = {name: getattr(self, name, None) for name in _QSA_CONFIG_FIELDS}
        if all(value is None for value in configured.values()):
            return

        missing = [name for name, value in configured.items() if value is None]
        if missing:
            raise ValueError(f"QSA config is missing required fields: {missing}")

        values = {name: int(cast(int, value)) for name, value in configured.items()}
        if any(value <= 0 for value in values.values()):
            raise ValueError(f"QSA config values must be positive: {values}")
        if values["indexer_kv_heads"] != 1:
            raise ValueError("the QSA MQA operators require indexer_kv_heads=1")
        if values["indexer_budget"] % values["indexer_compress_ratio"] != 0:
            raise ValueError(
                "indexer_budget must be divisible by indexer_compress_ratio"
            )
        block_topk = values["indexer_budget"] // values["indexer_compress_ratio"]
        if block_topk < 1:
            raise ValueError(
                "QSA requires indexer_budget / indexer_compress_ratio >= 1, "
                f"got {block_topk}"
            )
        rotary_dim = int(self.head_dim * self.partial_rotary_factor)
        if rotary_dim > values["indexer_head_dim"]:
            raise ValueError(
                "QSA indexer_head_dim must cover the attention rotary "
                f"dimension, got {values['indexer_head_dim']} < {rotary_dim}"
            )

    @property
    def layers_block_type(self) -> list[str]:
        return [
            "attention" if layer_type == "full_attention" else layer_type
            for layer_type in self.layer_types
        ]

    @property
    def ngram_context_len(self) -> int:
        if not self.ple_layer_ids:
            return 0
        return max(int(self.ngram_size) - 1, 0)

    @property
    def pd_handoff_alignment(self) -> int:
        """Token alignment a PD prefiller keep count must land on."""
        ratio = getattr(self, "indexer_compress_ratio", None)
        return int(ratio) if ratio is not None else 1

    @property
    def pd_required_connectors(self) -> tuple[str, ...]:
        """Connectors that can carry the packed GDN PLE window."""
        return _QWEN4_PD_CONNECTORS

    @property
    def pd_supports_aux_state_handoff(self) -> bool:
        """Push/Mooncake connectors transfer sub-group QSA tail carry in Mamba aux."""
        return True


class Qwen4MoeTextConfig(Qwen4ExpTextConfig):
    """Official ``model_type=qwen4_moe_text``. Same constructor as the base.

    AutoConfig refuses a registration whose class ``model_type`` differs from
    the key, and vLLM's config loader assigns ``model_type`` on the registered
    class. A subclass keeps that assignment off ``Qwen4ExpTextConfig``.
    ``PretrainedConfig`` turns a subclass into a dataclass and replaces
    ``__init__``; put the base constructor back so the Qwen4 checks still run.
    """

    model_type = "qwen4_moe_text"


Qwen4MoeTextConfig.__init__ = Qwen4ExpTextConfig.__init__


class Qwen4ExpConfig(PretrainedConfig):
    model_type = "qwen4_exp"
    sub_configs: ClassVar[dict[str, type[PretrainedConfig]]] = {
        "vision_config": Qwen4ExpVisionConfig,
        "text_config": Qwen4ExpTextConfig,
    }
    keys_to_ignore_at_inference = ["past_key_values"]

    def __init__(
        self,
        text_config: Qwen4ExpTextConfig | dict[str, Any] | None = None,
        vision_config: Qwen4ExpVisionConfig | dict[str, Any] | None = None,
        image_token_id: int = 248056,
        video_token_id: int = 248057,
        vision_start_token_id: int = 248053,
        vision_end_token_id: int = 248054,
        tie_word_embeddings: bool = False,
        rope_parameters: dict[str, Any] | None = None,
        **kwargs: Any,
    ) -> None:
        if text_config is not None:
            kwargs.pop("split_ngram_parts", None)

        text_kwargs = (
            dict(kwargs)
            if text_config is None
            and "hidden_size" in kwargs
            and "num_hidden_layers" in kwargs
            else {}
        )

        if isinstance(vision_config, dict):
            self.vision_config = self.sub_configs["vision_config"](**vision_config)
        elif vision_config is None:
            self.vision_config = self.sub_configs["vision_config"]()
        else:
            self.vision_config = vision_config

        if isinstance(text_config, dict):
            self.text_config = self.sub_configs["text_config"](**text_config)
        elif text_config is None:
            self.text_config = self.sub_configs["text_config"](**text_kwargs)
        else:
            self.text_config = text_config

        self.image_token_id = image_token_id
        self.video_token_id = video_token_id
        self.vision_start_token_id = vision_start_token_id
        self.vision_end_token_id = vision_end_token_id
        self.rope_parameters = rope_parameters or getattr(
            self.text_config, "rope_parameters", {}
        )
        super().__init__(**kwargs, tie_word_embeddings=tie_word_embeddings)


class Qwen4MoeConfig(Qwen4ExpConfig):
    """Official ``model_type=qwen4_moe``. Same object graph as ``Qwen4ExpConfig``.

    Nested text uses :class:`Qwen4MoeTextConfig`. Vision stays
    :class:`Qwen4ExpVisionConfig` and ``qwen4_moe_vision`` is not registered:
    AutoConfig would otherwise claim the nested vision dict itself.
    """

    model_type = "qwen4_moe"
    sub_configs: ClassVar[dict[str, type[PretrainedConfig]]] = {
        "vision_config": Qwen4ExpVisionConfig,
        "text_config": Qwen4MoeTextConfig,
    }


# Same reason as ``Qwen4MoeTextConfig``: keep ``Qwen4ExpConfig.__init__``,
# which builds text/vision through ``sub_configs`` instead of leaving dicts.
Qwen4MoeConfig.__init__ = Qwen4ExpConfig.__init__


__all__ = [
    "Qwen4ExpConfig",
    "Qwen4ExpTextConfig",
    "Qwen4ExpVisionConfig",
    "Qwen4MoeConfig",
    "Qwen4MoeTextConfig",
]


def _register_configs() -> None:
    """Make ``model_type = "qwen4_exp"`` resolvable by both vLLM and HF.

    In-tree these classes were reachable through
    ``vllm.transformers_utils.configs``; out of tree the two registries below
    cover the same code paths without patching anything:

    * ``AutoConfig.register`` -- the HF fallback ``get_config`` reaches when the
      model type is absent from vLLM's own registry.
    * ``vllm.transformers_utils.config._CONFIG_REGISTRY`` -- consulted *before*
      the HF path. It is a plain ``dict`` whose values are used as-is, so
      inserting the class objects is enough.

    Both are idempotent, so importing this module twice is harmless.

    v0.31.0: upstream vLLM ships its own ``vllm.models.qwen4_exp`` config
    (``Qwen4ExpConfig``/``Qwen4ExpTextConfig``) and
    pre-registers both keys in ``_CONFIG_REGISTRY``. The ILU plugin's model
    implementation consumes the ILU config subclass, so the plugin must
    *override* (not merely ``setdefault``) both registries to keep its config
    -- and the model that depends on it -- the
    canonical one for ``model_type = "qwen4_exp"``.

    Quantized checkpoints are renamed at quant time to ``qwen4_exp`` /
    ``qwen4_exp_text`` and ``Qwen4ExpForConditionalGeneration``. Official BF16
    checkpoints keep ``qwen4_moe`` / ``qwen4_moe_text``; those keys resolve to
    :class:`Qwen4MoeConfig` and :class:`Qwen4MoeTextConfig`, which are the
    Qwen4Exp config classes with only ``model_type`` changed.
    """
    from transformers import AutoConfig

    # The vision config deliberately reuses model_type "qwen4_exp" to match the
    # checkpoint's nested vision_config block, so it is *not* registered by
    # model type -- Qwen4ExpConfig.sub_configs is what reaches it. Official
    # checkpoints nest ``model_type: qwen4_moe_vision``; that key is also left
    # unregistered so AutoConfig cannot steal the dict from sub_configs.
    for cls in (
        Qwen4ExpConfig,
        Qwen4ExpTextConfig,
        Qwen4MoeConfig,
        Qwen4MoeTextConfig,
    ):
        AutoConfig.register(cls.model_type, cls, exist_ok=True)

    from vllm.transformers_utils import config as vllm_config_utils

    registry = vllm_config_utils._CONFIG_REGISTRY
    registry[Qwen4ExpConfig.model_type] = Qwen4ExpConfig
    registry[Qwen4ExpTextConfig.model_type] = Qwen4ExpTextConfig
    registry[Qwen4MoeConfig.model_type] = Qwen4MoeConfig
    registry[Qwen4MoeTextConfig.model_type] = Qwen4MoeTextConfig


_register_configs()
