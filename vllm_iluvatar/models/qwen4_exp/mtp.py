# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Qwen4Exp MTP drafter.

One full-attention ``Qwen4ExpDecoderLayer`` plus the two BF16 projections
``fc_embedding`` and ``fc_hidden``. The target model drops the ``mtp.``
prefix; this class loads those weights. The module tree is always
``layers.{num_hidden_layers + idx}`` (``layers.40`` on the 35B model, which is
also the QSA ``layer_id``). Official BF16 stores that block as
``mtp.layers.0``; the qmtp checkpoint already uses ``mtp.layers.40``.
"""

import copy
import re
from collections.abc import Iterable

import torch
from torch import nn
from vllm.config import VllmConfig
from vllm.distributed import get_pp_group
from vllm.logger import init_logger
from vllm.model_executor.layers.layernorm import GemmaRMSNorm
from vllm.model_executor.layers.linear import ReplicatedLinear
from vllm.model_executor.layers.logits_processor import LogitsProcessor
from vllm.model_executor.layers.quantization import QuantizationConfig
from vllm.model_executor.layers.vocab_parallel_embedding import (
    ParallelLMHead,
    VocabParallelEmbedding,
)
from vllm.model_executor.models.interfaces import LocalArgmaxMixin, SupportsPP
from vllm.model_executor.models.qwen3_5 import Qwen3_5Model
from vllm.model_executor.models.utils import (
    AutoWeightsLoader,
    PPMissingLayer,
    make_empty_intermediate_tensors_factory,
    maybe_fuse_shared_experts,
    maybe_prefix,
)
from vllm.sequence import IntermediateTensors

from .hyperconnection import GatedResidual, HyperConnectionConfig
from .model import (
    _HC_WEIGHTS_MAPPER,
    _QWEN4_EXP_IGNORED_MISSING_SUFFIXES,
    Qwen4ExpDecoderLayer,
    Qwen4ExpMixtureOfExperts,
)

# Attribute holding the unquantized-module prefix list, per config class.
_QUANT_EXCLUSION_ATTRS = (
    "ignored_layers",
    "modules_to_not_convert",
    "exclude_modules",
)

# Checkpoint lists unfused shard names; runtime builds fused linears. Emit the
# fused prefix too so ``is_layer_skipped`` matches even before
# ``packed_modules_mapping`` is attached to the shared quant config.
_FUSED_SUFFIX_ALIASES = (
    (".self_attn.q_proj", ".self_attn.qkv_proj"),
    (".self_attn.k_proj", ".self_attn.qkv_proj"),
    (".self_attn.v_proj", ".self_attn.qkv_proj"),
    (".shared_expert.gate_proj", ".shared_expert.gate_up_proj"),
    (".shared_expert.up_proj", ".shared_expert.gate_up_proj"),
    (".input_mix_weight_down", ".input_mix_weight_down_block_inject"),
    (".block_inject_weight", ".input_mix_weight_down_block_inject"),
)

logger = init_logger(__name__)

_MTP_LAYER_INDEX = re.compile(r"(^|\.)layers\.(\d+)(?=\.)")


def _alias_mtp_layer_index(
    name: str, num_hidden_layers: int, num_mtp_layers: int
) -> str:
    """Map a checkpoint MTP layer index onto the single module tree.

    Official BF16 numbers the draft stack from zero (``layers.0``). The qmtp
    checkpoint already uses the module key ``layers.{num_hidden_layers + idx}``.
    An index that is already a module key is left alone; a stack index below
    ``num_mtp_layers`` is shifted up. The two ranges do not overlap on Qwen4-35B
    (40 backbone layers, 1 MTP layer).
    """
    if num_mtp_layers < 1:
        return name
    module_lo = int(num_hidden_layers)
    module_hi = module_lo + int(num_mtp_layers)

    def repl(match: re.Match[str]) -> str:
        idx = int(match.group(2))
        if module_lo <= idx < module_hi:
            mapped = idx
        elif 0 <= idx < int(num_mtp_layers):
            mapped = module_lo + idx
        else:
            mapped = idx
        return f"{match.group(1)}layers.{mapped}"

    return _MTP_LAYER_INDEX.sub(repl, name, count=1)


def _remap_mtp_weight_name(
    name: str,
    *,
    num_hidden_layers: int,
    num_mtp_layers: int = 1,
) -> str | None:
    """Keep MTP, embed, and lm_head rows; drop the target backbone.

    ``mtp.layers.0`` and ``mtp.layers.{num_hidden_layers}`` both land on
    ``model.layers.{num_hidden_layers}``.
    """
    for checkpoint_prefix in ("model.language_model.", "language_model."):
        if name.startswith(checkpoint_prefix):
            name = name.removeprefix(checkpoint_prefix)
            break
    if name.startswith("embed_tokens."):
        name = f"model.{name}"
    if name.startswith("mtp.shared_head.head."):
        return name.replace("mtp.shared_head.head.", "lm_head.", 1)
    if name.startswith("lm_head."):
        return name
    if name.startswith("model.lm_head."):
        return name.removeprefix("model.")
    if name.startswith("model.embed_tokens."):
        return name
    if name.startswith("mtp."):
        name = name.replace("mtp.", "model.", 1)
        return _alias_mtp_layer_index(name, num_hidden_layers, num_mtp_layers)
    return None


def mtp_draft_module_name(num_hidden_layers: int, idx: int = 0) -> str:
    """Relative draft module name, for example ``layers.40``."""
    return f"layers.{int(num_hidden_layers) + int(idx)}"


def mtp_draft_layer_prefix(prefix: str, num_hidden_layers: int, idx: int = 0) -> str:
    """Construction prefix. The layer number matches the module name."""
    name = mtp_draft_module_name(num_hidden_layers, idx)
    return f"{prefix}.{name}" if prefix else name


def mtp_draft_layer_key(
    num_hidden_layers: int,
    spec_step_idx: int = 0,
    num_mtp_layers: int = 1,
) -> str:
    """``ModuleDict`` key. ``spec_step_idx`` cycles inside ``num_mtp_layers``."""
    if num_mtp_layers < 1:
        raise ValueError("num_mtp_layers must be positive")
    return str(int(num_hidden_layers) + (int(spec_step_idx) % int(num_mtp_layers)))


def _remap_mtp_quant_exclusions(
    quant_config: QuantizationConfig | None,
    *,
    num_hidden_layers: int,
    num_mtp_layers: int,
    draft_prefix: str = "mtp",
) -> QuantizationConfig | None:
    """Map checkpoint MTP ignore prefixes onto draft construction prefixes.

    Official FP8 configs list BF16 MTP modules as ``mtp.layers.0.self_attn.*``.
    The draft builds those modules under ``mtp.layers.{num_hidden_layers}.*``
    (``layers.40`` on the 35B). ``is_layer_skipped`` compares prefixes
    literally, so without this remap the BF16 attention weights get an FP8
    method with no scale and ``qkv_proj`` emits Inf/NaN.
    """
    if quant_config is None or num_mtp_layers < 1:
        return quant_config

    exclusion_attr: str | None = None
    patterns: list[str] | None = None
    for attr in _QUANT_EXCLUSION_ATTRS:
        value = getattr(quant_config, attr, None)
        if value:
            exclusion_attr = attr
            patterns = list(value)
            break
    if not patterns or exclusion_attr is None:
        return quant_config

    draft_root = draft_prefix.rstrip(".")
    extra: list[str] = []
    seen = set(patterns)

    def _add(name: str) -> None:
        if name not in seen:
            seen.add(name)
            extra.append(name)

    for offset in range(int(num_mtp_layers)):
        marker = f"mtp.layers.{offset}."
        draft_layer = f"{draft_root}.layers.{int(num_hidden_layers) + offset}."
        for pattern in patterns:
            idx = pattern.find(marker)
            if idx < 0:
                continue
            mapped = draft_layer + pattern[idx + len(marker) :]
            _add(mapped)
            for unfused, fused in _FUSED_SUFFIX_ALIASES:
                if mapped.endswith(unfused):
                    _add(mapped[: -len(unfused)] + fused)
    if not extra:
        return quant_config

    # Target may share this object; copy before widening the list.
    quant_config = copy.copy(quant_config)
    setattr(quant_config, exclusion_attr, patterns + extra)
    logger.info(
        "Qwen4Exp MTP: mapped %d checkpoint quant exclusions (%s) onto draft "
        "prefixes: %s",
        len(extra),
        exclusion_attr,
        ", ".join(extra),
    )
    return quant_config


class Qwen4ExpMultiTokenPredictor(nn.Module):
    hf_to_vllm_mapper = Qwen3_5Model.hf_to_vllm_mapper | _HC_WEIGHTS_MAPPER

    def __init__(self, *, vllm_config: VllmConfig, prefix: str = "") -> None:
        super().__init__()
        config = vllm_config.model_config.hf_text_config
        self.config = config
        self.vocab_size = config.vocab_size
        self.hidden_size = int(config.hidden_size)
        self.hc_count = int(config.hc_count)
        self.num_mtp_layers = int(getattr(config, "mtp_num_hidden_layers", 1) or 1)
        if self.num_mtp_layers < 1:
            raise ValueError("Qwen4Exp MTP requires mtp_num_hidden_layers >= 1")

        self.embed_tokens = VocabParallelEmbedding(self.vocab_size, self.hidden_size)
        # Checkpoint rows are BF16 and the quant ignore matches ``mtp.*``.
        # Pass no quant config so a target regex cannot claim these projections.
        self.fc_embedding = ReplicatedLinear(
            self.hidden_size,
            self.hidden_size,
            bias=False,
            return_bias=False,
            quant_config=None,
            prefix=f"{prefix}.fc_embedding",
        )
        self.fc_hidden = ReplicatedLinear(
            self.hidden_size,
            self.hidden_size,
            bias=False,
            return_bias=False,
            quant_config=None,
            prefix=f"{prefix}.fc_hidden",
        )
        # Module key and QSA layer_id stay ``num_hidden_layers + idx``
        # (``"40"`` on the 35B model). Official disk names ``mtp.layers.0`` are
        # rewritten onto that key in ``load_weights``.
        self.mtp_start_layer_idx = int(config.num_hidden_layers)
        self.layers = nn.ModuleDict(
            {
                str(self.mtp_start_layer_idx + idx): Qwen4ExpDecoderLayer(
                    vllm_config,
                    layer_type="full_attention",
                    prefix=mtp_draft_layer_prefix(
                        prefix, self.mtp_start_layer_idx, idx
                    ),
                )
                for idx in range(self.num_mtp_layers)
            }
        )
        self.pre_fc_norm_embedding = GemmaRMSNorm(
            self.hidden_size, eps=config.rms_norm_eps
        )
        self.pre_fc_norm_hidden = GemmaRMSNorm(
            self.hidden_size * self.hc_count, eps=config.rms_norm_eps
        )
        hc_config = HyperConnectionConfig(
            hc_count=config.hc_count,
            hidden_size=config.hidden_size,
            params_dtype=torch.bfloat16,
            hc_lowrank=config.hc_lowrank,
            rms_norm_eps=config.rms_norm_eps,
            hc_per_branch_norm=True,
        )
        self.hyper_connection_mixer = GatedResidual(
            hc_config,
            use_combine=False,
            prefix=maybe_prefix(prefix, "hyper_connection_mixer"),
        )
        # Scale-1 injection: 2 * sigmoid(0 / hc_count) == 1, so the embedding
        # is added onto every HC stream. The ixformer combine requires the
        # logit tensor; a null logit is not the unscaled add.
        self.register_buffer(
            "_embed_injection",
            torch.zeros(
                vllm_config.scheduler_config.max_num_batched_tokens,
                self.hc_count,
                dtype=vllm_config.model_config.dtype,
            ),
            persistent=False,
        )
        self.make_empty_intermediate_tensors = make_empty_intermediate_tensors_factory(
            ["hidden_states"], self.hidden_size * self.hc_count
        )
        first_key = mtp_draft_layer_key(
            self.mtp_start_layer_idx, 0, self.num_mtp_layers
        )
        mlp = self.layers[first_key].mlp
        self.is_fused_shared_expert_enabled = bool(
            getattr(mlp, "is_fused_shared_expert_enabled", False)
        )

    def embed_input_ids(self, input_ids: torch.Tensor) -> torch.Tensor:
        return self.embed_tokens(input_ids)

    def set_qsa_carry_persist(self, enabled: bool) -> None:
        """Toggle QSA carry persistence across MTP draft layers."""
        for layer in self.layers.values():
            indexer = getattr(getattr(layer, "self_attn", None), "indexer", None)
            carry = getattr(indexer, "pool_carry", None)
            if carry is not None:
                carry.persist_enabled = enabled

    def forward(
        self,
        input_ids: torch.Tensor | None,
        positions: torch.Tensor,
        hidden_states: torch.Tensor | None = None,
        intermediate_tensors: IntermediateTensors | None = None,
        inputs_embeds: torch.Tensor | None = None,
        spec_step_idx: int = 0,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor] | IntermediateTensors:
        if get_pp_group().is_first_rank:
            if hidden_states is None:
                raise ValueError("Qwen4Exp MTP requires target hidden states")
            if inputs_embeds is None:
                if input_ids is None:
                    raise ValueError("Qwen4Exp MTP requires input_ids or inputs_embeds")
                inputs_embeds = self.embed_input_ids(input_ids)
            inputs_embeds = self.pre_fc_norm_embedding(inputs_embeds)
            inputs_embeds = self.fc_embedding(inputs_embeds)

            num_tokens = hidden_states.shape[0]
            hidden_states = self.pre_fc_norm_hidden(hidden_states)
            flat = hidden_states.reshape(num_tokens * self.hc_count, self.hidden_size)
            projected = self.fc_hidden(flat)
            hidden_states = projected.view(
                num_tokens, self.hc_count, self.hidden_size
            ).flatten(-2)
            prev_block_output = inputs_embeds
            prev_injection = self._embed_injection[:num_tokens]
        else:
            if intermediate_tensors is None:
                raise ValueError("pipeline stage requires intermediate tensors")
            hidden_states = intermediate_tensors["hidden_states"]
            prev_block_output = None
            prev_injection = None

        layer = self.layers[
            mtp_draft_layer_key(
                self.mtp_start_layer_idx,
                spec_step_idx,
                self.num_mtp_layers,
            )
        ]
        # Multi-step draft decode (spec_step_idx > 0) runs on unverified tokens;
        # keep the committed prefill QSA carry page untouched for KV push.
        indexer = getattr(layer.self_attn, "indexer", None)
        carry = getattr(indexer, "pool_carry", None)
        suppress_persist = spec_step_idx > 0 and carry is not None
        prev_persist = carry.persist_enabled if suppress_persist else True
        if suppress_persist:
            carry.persist_enabled = False
        try:
            hidden_states, block_output, injection = layer(
                hidden_states=hidden_states,
                prev_block_output=prev_block_output,
                prev_injection=prev_injection,
                positions=positions,
                input_ids=None,
                query_start_loc=None,
                ngram_context=None,
                ple_conv_state=None,
                ple_state_indices=None,
                state_indices=None,
            )
        finally:
            if suppress_persist:
                carry.persist_enabled = prev_persist
        if not get_pp_group().is_last_rank:
            hidden_states = layer.mlp_hyper_connection.combine(
                hidden_states, block_output, injection
            )
            return IntermediateTensors({"hidden_states": hidden_states})

        multi_hidden, sample_hidden_states, _ = (
            self.hyper_connection_mixer.combine_and_mix(
                hidden_states, block_output, injection
            )
        )
        return sample_hidden_states, multi_hidden


class Qwen4ExpMTP(LocalArgmaxMixin, nn.Module, SupportsPP, Qwen4ExpMixtureOfExperts):
    # Validated for greedy vocab-parallel local argmax and TP>1 in-graph
    # all_reduce via IluLogitsProcessor on ivcore11.
    supports_draft_local_argmax: bool = True
    supports_in_graph_local_argmax: bool = True
    packed_modules_mapping = {
        "qkv_proj": ["q_proj", "k_proj", "v_proj"],
        "gate_up_proj": ["gate_proj", "up_proj"],
        "in_proj_qkvz": ["in_proj_qkv", "in_proj_z"],
        "in_proj_ba": ["in_proj_b", "in_proj_a"],
        "input_mix_weight_down_block_inject": [
            "input_mix_weight_down",
            "block_inject_weight",
            "_input_mix_padding",
        ],
    }

    def __init__(self, *, vllm_config: VllmConfig, prefix: str = "") -> None:
        super().__init__()
        config = vllm_config.model_config.hf_text_config
        draft_prefix = maybe_prefix(prefix, "mtp")
        num_mtp_layers = int(getattr(config, "mtp_num_hidden_layers", 1) or 1)
        remapped = _remap_mtp_quant_exclusions(
            vllm_config.quant_config,
            num_hidden_layers=int(config.num_hidden_layers),
            num_mtp_layers=num_mtp_layers,
            draft_prefix=draft_prefix,
        )
        if remapped is not vllm_config.quant_config:
            vllm_config = copy.copy(vllm_config)
            vllm_config.quant_config = remapped
        self.vllm_config = vllm_config
        self.config = config
        self.quant_config = vllm_config.quant_config
        if vllm_config.cache_config.mamba_cache_mode == "all":
            raise NotImplementedError(
                "Qwen4ExpMTP does not support mamba_cache_mode='all'; "
                "use '--mamba-cache-mode=align'"
            )
        self.model = Qwen4ExpMultiTokenPredictor(
            vllm_config=vllm_config,
            prefix=draft_prefix,
        )
        if get_pp_group().is_last_rank:
            self.lm_head = ParallelLMHead(
                config.vocab_size,
                config.hidden_size,
                prefix=maybe_prefix(prefix, "lm_head"),
            )
        else:
            self.lm_head = PPMissingLayer()
        self.logits_processor = LogitsProcessor(config.vocab_size)
        self.make_empty_intermediate_tensors = (
            self.model.make_empty_intermediate_tensors
        )
        self.set_moe_parameters(self.model.layers.values())

    def embed_input_ids(self, input_ids: torch.Tensor) -> torch.Tensor:
        return self.model.embed_input_ids(input_ids)

    def set_qsa_carry_persist(self, enabled: bool) -> None:
        self.model.set_qsa_carry_persist(enabled)

    def forward(
        self,
        input_ids: torch.Tensor | None,
        positions: torch.Tensor,
        hidden_states: torch.Tensor | None = None,
        intermediate_tensors: IntermediateTensors | None = None,
        inputs_embeds: torch.Tensor | None = None,
        spec_step_idx: int = 0,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor] | IntermediateTensors:
        return self.model(
            input_ids,
            positions,
            hidden_states,
            intermediate_tensors,
            inputs_embeds,
            spec_step_idx=spec_step_idx,
        )

    def compute_logits(
        self,
        hidden_states: torch.Tensor,
        spec_step_idx: int = 0,
    ) -> torch.Tensor | None:
        del spec_step_idx
        return self.logits_processor(self.lm_head, hidden_states)

    def get_top_tokens(
        self,
        hidden_states: torch.Tensor,
        spec_step_idx: int = 0,
    ) -> torch.Tensor:
        del spec_step_idx
        return self.logits_processor.get_top_tokens(self.lm_head, hidden_states)

    def load_weights(self, weights: Iterable[tuple[str, torch.Tensor]]) -> set[str]:
        num_hidden_layers = int(self.config.num_hidden_layers)
        num_mtp_layers = int(getattr(self.config, "mtp_num_hidden_layers", 1) or 1)

        def remapped():
            for name, weight in weights:
                mapped = _remap_mtp_weight_name(
                    name,
                    num_hidden_layers=num_hidden_layers,
                    num_mtp_layers=num_mtp_layers,
                )
                if mapped is not None:
                    yield mapped, weight

        fused = maybe_fuse_shared_experts(
            remapped(),
            enabled=self.model.is_fused_shared_expert_enabled,
            n_routed_experts=getattr(self.config, "num_experts", 0) or 0,
            n_shared_experts=1,
            ckpt_prefix="mlp.shared_expert",
        )
        loader = AutoWeightsLoader(
            self,
            ignore_unexpected_suffixes=_QWEN4_EXP_IGNORED_MISSING_SUFFIXES.copy(),
        )
        return loader.load_weights(fused, mapper=self.model.hf_to_vllm_mapper)
