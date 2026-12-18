# SPDX-License-Identifier: Apache-2.0
"""Frozen KVCacheSpec subclasses carrying explicit companion-plane and role tags.

Upstream vLLM 0.31.0 ``FullAttentionSpec`` and ``SlidingWindowSpec`` do not
declare ``cache_dtype_str`` (unlike ``MLAAttentionSpec`` and
``SlidingWindowMLASpec``). Subclassing them here lets companion-plane models
(e.g., Step-5 INT8 GQA) attach an immutable ``cache_dtype_str`` tag while
preserving upstream ``KVCacheSpecRegistry`` MRO manager resolution,
``UniformTypeKVCacheSpecs`` compatibility, pickling across Worker/EngineCore,
and upstream ``merge()`` semantics without hand-listing upstream fields or
patching frozen upstream dataclasses.

``TaggedCircularBufferSpec`` similarly lets circular-buffer owners (e.g.,
DeepSeek-V4.1 compressor state rings) declare an explicit
``kv_cache_grouping_role`` without layer-name substring heuristics.
"""

from __future__ import annotations

from dataclasses import dataclass, fields
from typing import Any

from typing_extensions import Self
from vllm.v1.kv_cache_interface import (
    CircularBufferSpec,
    FullAttentionSpec,
    KVCacheSpec,
    SlidingWindowSpec,
)


class CompanionSpecMergeError(AssertionError, ValueError):
    """An incompatible group is non-uniform under upstream KV planning."""


def _supports_companion_tag(spec_cls: type[Any]) -> bool:
    return any(f.name == "cache_dtype_str" for f in fields(spec_cls))


def _copy_base_init_fields(spec: Any, base_cls: type[Any]) -> dict[str, Any]:
    return {f.name: getattr(spec, f.name) for f in fields(base_cls) if f.init}


def _reject_companion_tag_stripping(
    spec: Any, target_cls: type[Any], **updates: Any
) -> Any:
    """Reject conversions that would drop ``cache_dtype_str`` from a companion spec."""
    tag = getattr(spec, "cache_dtype_str", None)
    if tag is not None:
        if not isinstance(target_cls, type) or not _supports_companion_tag(target_cls):
            raise ValueError(
                f"Cannot convert {type(spec).__name__} (cache_dtype_str={tag!r}) "
                f"to {target_cls!r}: target spec would silently strip companion-plane "
                "metadata. Disable --disable-hybrid-kv-cache-manager or preserve a "
                "Companion*Spec subclass."
            )
        if "cache_dtype_str" in updates and updates["cache_dtype_str"] != tag:
            raise ValueError(
                f"Cannot rewrite companion cache_dtype_str from {tag!r} to "
                f"{updates['cache_dtype_str']!r}"
            )
        updates.setdefault("cache_dtype_str", tag)
    kwargs = {
        f.name: getattr(spec, f.name)
        for f in fields(target_cls)
        if f.init and hasattr(spec, f.name)
    }
    kwargs.update(updates)
    return target_cls(**kwargs)


@dataclass(frozen=True, kw_only=True)
class CompanionFullAttentionSpec(FullAttentionSpec):
    """Full-attention KV spec tagged for contiguous companion-plane lifecycle."""

    cache_dtype_str: str | None = None

    @classmethod
    def merge(cls, specs: list[Self]) -> Self:
        if not specs or not all(isinstance(spec, cls) for spec in specs):
            raise CompanionSpecMergeError(
                f"All attention layers in the same KV cache group must be "
                f"{cls.__name__} (cannot mix companion and non-companion specs)."
            )
        tags = {spec.cache_dtype_str for spec in specs}
        if len(tags) != 1:
            raise CompanionSpecMergeError(
                "All companion attention layers in the same KV cache group must "
                f"share cache_dtype_str, got {sorted(tags, key=str)}"
            )
        merged = FullAttentionSpec.merge(specs)
        if isinstance(merged, cls) and merged.cache_dtype_str == next(iter(tags)):
            return merged
        return cls(
            **_copy_base_init_fields(merged, FullAttentionSpec),
            cache_dtype_str=tags.pop(),
        )

    def replace_as(self, target_cls: type[KVCacheSpec], **updates: Any) -> KVCacheSpec:
        return _reject_companion_tag_stripping(self, target_cls, **updates)


@dataclass(frozen=True, kw_only=True)
class CompanionSlidingWindowSpec(SlidingWindowSpec):
    """Sliding-window KV spec tagged for contiguous companion-plane lifecycle."""

    cache_dtype_str: str | None = None

    @classmethod
    def merge(cls, specs: list[Self]) -> Self:
        if not specs or not all(isinstance(spec, cls) for spec in specs):
            raise CompanionSpecMergeError(
                f"All sliding-window layers in the same KV cache group must be "
                f"{cls.__name__} (cannot mix companion and non-companion specs)."
            )
        tags = {spec.cache_dtype_str for spec in specs}
        if len(tags) != 1:
            raise CompanionSpecMergeError(
                "All companion sliding-window layers in the same KV cache group "
                f"must share cache_dtype_str, got {sorted(tags, key=str)}"
            )
        merged = SlidingWindowSpec.merge(specs)
        if isinstance(merged, cls) and merged.cache_dtype_str == next(iter(tags)):
            return merged
        return cls(
            **_copy_base_init_fields(merged, SlidingWindowSpec),
            cache_dtype_str=tags.pop(),
        )

    def is_uniform_with_collection(
        self, kv_cache_specs: dict[str, KVCacheSpec]
    ) -> bool:
        return all(
            isinstance(spec, CompanionSlidingWindowSpec)
            and spec.sliding_window == self.sliding_window
            and spec.cache_dtype_str == self.cache_dtype_str
            for spec in kv_cache_specs.values()
        )

    def replace_as(self, target_cls: type[KVCacheSpec], **updates: Any) -> KVCacheSpec:
        return _reject_companion_tag_stripping(self, target_cls, **updates)


@dataclass(frozen=True, kw_only=True)
class TaggedCircularBufferSpec(CircularBufferSpec):
    """Circular-buffer spec with an explicit PP grouping role attribute."""

    kv_cache_grouping_role: str = ""


__all__ = [
    "CompanionFullAttentionSpec",
    "CompanionSlidingWindowSpec",
    "CompanionSpecMergeError",
    "TaggedCircularBufferSpec",
]
