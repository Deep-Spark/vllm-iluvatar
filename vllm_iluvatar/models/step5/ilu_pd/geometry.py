# SPDX-License-Identifier: Apache-2.0
"""Normalize the Step5 wire pages before native global cache planning."""

from collections.abc import Callable
from dataclasses import replace

import torch
from vllm.v1.kv_cache_interface import (
    CircularBufferSpec,
    FullAttentionSpec,
    KVCacheConfig,
    KVCacheSpec,
    MLAAttentionSpec,
    SlidingWindowSpec,
    UniformTypeKVCacheSpecs,
)

from .policy import (
    ATTENTION_BLOCK,
    EXTRA_RETAINED,
    PAGE_BYTES,
    PRODUCER_RETAINED,
    WINDOW,
)


def normalize_specs(
    specs: dict[str, KVCacheSpec],
    *,
    extra_retained_tokens: int = EXTRA_RETAINED,
    pack_full_attention: bool = False,
) -> dict[str, KVCacheSpec]:
    normalized = {}
    for name, spec in specs.items():
        if type(spec) is CircularBufferSpec:
            if (spec.num_kv_heads, spec.head_size, spec.head_size_v, spec.dtype) != (
                1,
                512,
                0,
                torch.bfloat16,
            ):
                raise ValueError(f"{name}: unsupported Step5 ring geometry")
            tokens = PAGE_BYTES // (spec.num_heads * spec.state_content_size_bytes)
        elif type(spec) is MLAAttentionSpec:
            if (
                spec.num_kv_heads,
                spec.head_size,
                spec.tokens_per_state,
                spec.dtype,
            ) != (1, 256, 8, torch.uint8):
                raise ValueError(f"{name}: unsupported Step5 summary geometry")
            tokens = (
                PAGE_BYTES
                * spec.tokens_per_state
                // (spec.num_heads * spec.state_content_size_bytes)
            )
        elif type(spec) in (FullAttentionSpec, SlidingWindowSpec):
            if spec.head_size != 192 or spec.head_size_v != 192:
                raise ValueError(f"{name}: unsupported Step5 attention geometry")
            tokens = ATTENTION_BLOCK
            if pack_full_attention and type(spec) is FullAttentionSpec:
                if spec.dtype != torch.uint8:
                    raise ValueError(f"{name}: dense Step5 pages require FP8 KV")
                token_bytes = spec.num_heads * spec.state_content_size_bytes
                tokens, remainder = divmod(PAGE_BYTES, token_bytes)
                if remainder or tokens % ATTENTION_BLOCK:
                    raise ValueError(
                        f"{name}: dense Step5 pages require whole kernel blocks"
                    )
        else:
            raise ValueError(
                f"{name}: unsupported Step5 cache spec {type(spec).__name__}"
            )
        if not isinstance(spec, MLAAttentionSpec) and spec.tokens_per_state != 1:
            raise ValueError(
                f"{name}: Step5 attention and ring require one state per token"
            )
        new = replace(
            spec,
            block_size=tokens,
            page_size_padded=(
                None
                if isinstance(spec, MLAAttentionSpec)
                or (pack_full_attention and type(spec) is FullAttentionSpec)
                else PAGE_BYTES
            ),
        )
        if isinstance(new, SlidingWindowSpec):
            if new.sliding_window != WINDOW:
                raise ValueError(f"{name}: Step5 PD requires a 512-token SWA window")
            new = replace(
                new,
                extra_retained_tokens=max(
                    new.extra_retained_tokens, extra_retained_tokens
                ),
            )
        if (
            new.unpadded_page_size_bytes > PAGE_BYTES
            or new.page_size_bytes != PAGE_BYTES
        ):
            raise ValueError(f"{name}: Step5 payload does not fit the 24KiB wire page")
        normalized[name] = new
    return normalized


def plan_cache_configs(config, worker_specs, available_memory, planner: Callable):
    """Validate wire layout and retention before the workers allocate storage."""
    transfer = getattr(config, "kv_transfer_config", None)
    retained = (
        PRODUCER_RETAINED
        if transfer is not None and transfer.kv_role == "kv_producer"
        else EXTRA_RETAINED
    )
    # Full-history pages use whole existing 16-token kernel tiles. SWA/MTP
    # retention and the common 24-KiB allocation stay unchanged.
    # Only OptNixl negotiates heterogeneous dense-page transfer units.
    packed = getattr(transfer, "kv_connector", None) == "OptNixlConnector"
    normalized = [
        normalize_specs(
            specs, extra_retained_tokens=retained, pack_full_attention=packed
        )
        for specs in worker_specs
    ]
    configs: list[KVCacheConfig] = planner(config, normalized, available_memory)
    for cache in configs:
        for group in cache.kv_cache_groups:
            # All PP stages share group slots, even when this stage owns no layer.
            if not group.layer_names:
                continue
            spec = group.kv_cache_spec
            specs = (
                spec.kv_cache_specs
                if isinstance(spec, UniformTypeKVCacheSpecs)
                else {group.layer_names[0]: spec}
            )
            if specs != normalize_specs(
                specs, extra_retained_tokens=retained, pack_full_attention=packed
            ):
                raise RuntimeError(
                    "vLLM cache planning changed Step5 wire geometry or SWA "
                    "retention; check the plugin cache-policy registration"
                )
    return configs
