# SPDX-License-Identifier: Apache-2.0
"""Model-agnostic PP virtual-layer topology resolution and wire codec."""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from contextlib import suppress
from dataclasses import dataclass
from typing import Any

from vllm import envs
from vllm.distributed.utils import get_pp_indices
from vllm.model_executor.models.utils import extract_layer_index

_WIRE_PREFIX = "v1:"
_MTP_NAME_MARKERS = (".mtp_block.", "draft_model", ".mtp.layers.", ".mtp.")


def is_mtp_layer_name(
    layer_name: str,
    *,
    is_eagle_group: bool = False,
    target_total_layers: int | None = None,
) -> bool:
    """Return True if ``layer_name`` belongs to a draft/MTP KV cache group.

    Explicit name markers (e.g. ``.mtp_block.``) distinguish MTP layers even
    when a looped target model's effective virtual layer index collides with
    the MTP physical layer index (such as layer 78 in GLM-5.4).
    """
    if (
        is_eagle_group
        or layer_name.startswith("mtp.")
        or any(marker in layer_name for marker in _MTP_NAME_MARKERS)
    ):
        return True
    if target_total_layers is not None:
        with suppress(AssertionError, ValueError):
            if extract_layer_index(layer_name) >= target_total_layers:
                return True
    return False


def _coalesce_spans(indices: Iterable[int]) -> list[tuple[int, int]]:
    ordered = sorted(set(int(i) for i in indices))
    if not ordered:
        return []
    spans: list[tuple[int, int]] = []
    start = prev = ordered[0]
    for idx in ordered[1:]:
        if idx == prev + 1:
            prev = idx
        else:
            spans.append((start, prev + 1))
            start = prev = idx
    spans.append((start, prev + 1))
    return spans


def _format_spans(indices: Iterable[int]) -> str:
    return ",".join(f"{s}-{e}" for s, e in _coalesce_spans(indices))


@dataclass(frozen=True)
class PPTopologySpec:
    """Explicit virtual-layer ownership across all PP stages of an engine."""

    pp_size: int
    stage_layer_sets: tuple[frozenset[int], ...]
    effective_num_layers: int
    physical_num_layers: int
    extra_kv_layer_indices: frozenset[int] = frozenset()

    @classmethod
    def from_mapping(cls, raw: PPTopologySpec | Mapping[str, Any]) -> PPTopologySpec:
        if isinstance(raw, cls):
            return raw
        stage_sets = tuple(
            frozenset(int(i) for i in s) for s in raw["stage_layer_sets"]
        )
        extra = frozenset(int(i) for i in raw.get("extra_kv_layer_indices", ()))
        return cls(
            pp_size=int(raw["pp_size"]),
            stage_layer_sets=stage_sets,
            effective_num_layers=int(raw["effective_num_layers"]),
            physical_num_layers=int(raw["physical_num_layers"]),
            extra_kv_layer_indices=extra,
        )

    def is_standard_contiguous(self) -> bool:
        if (
            self.effective_num_layers != self.physical_num_layers
            or len(self.stage_layer_sets) != self.pp_size
        ):
            return False
        cursor = 0
        for layer_set in self.stage_layer_sets:
            if not layer_set:
                return False
            spans = _coalesce_spans(layer_set)
            if len(spans) != 1 or spans[0][0] != cursor:
                return False
            cursor = spans[0][1]
        return cursor == self.effective_num_layers

    def to_wire_string(self) -> str:
        """Encode either legacy counts or ``v1:<stage0>;<stage1>;...``."""
        if self.is_standard_contiguous():
            return ",".join(str(len(s)) for s in self.stage_layer_sets)
        return _WIRE_PREFIX + ";".join(_format_spans(s) for s in self.stage_layer_sets)


def parse_pp_stage_layer_sets(pp_split: str | None) -> tuple[frozenset[int], ...]:
    """Parse both legacy comma counts and ``v1:a-b,c-d;...`` stage descriptors."""
    if not pp_split:
        return ()
    text = pp_split.strip()
    if not text:
        return ()
    if text.startswith(_WIRE_PREFIX):
        body = text[len(_WIRE_PREFIX) :]
        stage_tokens = body.split(";")
        stages: list[frozenset[int]] = []
        for stage_tok in stage_tokens:
            stage_tok = stage_tok.strip()
            if not stage_tok:
                stages.append(frozenset())
                continue
            layers: set[int] = set()
            for part in stage_tok.split(","):
                part = part.strip()
                if not part:
                    continue
                if "-" in part:
                    s_str, e_str = part.split("-", 1)
                    s, e = int(s_str), int(e_str)
                    if e <= s:
                        raise ValueError(
                            f"Invalid PP stage span {part!r} in {pp_split!r}"
                        )
                    layers.update(range(s, e))
                else:
                    layers.add(int(part))
            stages.append(frozenset(layers))
        return tuple(stages)

    counts = [int(x.strip()) for x in text.split(",") if x.strip()]
    cursor = 0
    stages = []
    for count in counts:
        if count < 0:
            raise ValueError(f"Negative layer count in pp_split={pp_split!r}")
        stages.append(frozenset(range(cursor, cursor + count)))
        cursor += count
    return tuple(stages)


def pp_stage_layer_set(pp_split: str | None, pp_rank: int) -> frozenset[int]:
    """Return the exact set of effective layer indices owned by ``pp_rank``."""
    stage_sets = parse_pp_stage_layer_sets(pp_split)
    if pp_rank < 0 or pp_rank >= len(stage_sets):
        raise IndexError(
            f"pp_rank={pp_rank} out of bounds for pp_split={pp_split!r} "
            f"(stages={len(stage_sets)})"
        )
    return stage_sets[pp_rank]


def pp_num_stages(pp_split: str | None) -> int:
    return len(parse_pp_stage_layer_sets(pp_split))


def pp_total_layers(pp_split: str | None) -> int:
    stages = parse_pp_stage_layer_sets(pp_split)
    if not stages:
        return 0
    union: set[int] = set()
    for stage in stages:
        union.update(stage)
    return len(union)


def _get_hf_text_layer_count(vllm_config: Any) -> int:
    model_config = vllm_config.model_config
    hf_text_config = getattr(model_config, "hf_text_config", None)
    if hf_text_config is not None and hasattr(hf_text_config, "num_hidden_layers"):
        return int(hf_text_config.num_hidden_layers)
    return int(model_config.hf_config.num_hidden_layers)


def resolve_pp_topology(vllm_config: Any) -> PPTopologySpec | None:
    """Resolve model-specific virtual PP topology via ``ArchConfigConvertor`` hook."""
    if vllm_config is None:
        return None
    model_config = getattr(vllm_config, "model_config", None)
    hf_config = getattr(model_config, "hf_config", None)
    if hf_config is None:
        return None
    try:
        from vllm.transformers_utils.model_arch_config_convertor import (
            MODEL_ARCH_CONFIG_CONVERTORS,
        )
    except Exception:
        return None

    model_type = getattr(hf_config, "model_type", None)
    convertor_cls = MODEL_ARCH_CONFIG_CONVERTORS.get(model_type)
    if convertor_cls is None:
        return None
    hf_text_config = getattr(model_config, "hf_text_config", hf_config)
    convertor = convertor_cls(hf_config, hf_text_config)
    hook = getattr(convertor, "get_pp_topology_spec", None)
    if not callable(hook):
        return None
    raw = hook(vllm_config)
    if raw is None:
        return None
    return PPTopologySpec.from_mapping(raw)


def resolve_pp_split(vllm_config: Any) -> str:
    """Resolve canonical PP stage split string for handshake & pairing."""
    topo = resolve_pp_topology(vllm_config)
    if topo is not None:
        return topo.to_wire_string()

    env_partition = envs.VLLM_PP_LAYER_PARTITION
    if env_partition:
        return str(env_partition)

    pp_size = int(vllm_config.parallel_config.pipeline_parallel_size)
    num_hidden_layers = _get_hf_text_layer_count(vllm_config)
    return ",".join(
        str(end - start)
        for start, end in (
            get_pp_indices(num_hidden_layers, rank, pp_size) for rank in range(pp_size)
        )
    )
