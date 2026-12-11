# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""GLM5Next HiSparse layout for token KV and pooled indexer pages."""

from __future__ import annotations

from collections.abc import Mapping
from typing import TYPE_CHECKING, cast

from vllm.config import VllmConfig
from vllm.utils.math_utils import cdiv
from vllm.v1.hisparse.layout import HISPARSE_HOT_SUFFIX, HISPARSE_RESIDENT_SUFFIX
from vllm.v1.hisparse.runtime import ResolvedHiSparseConfig
from vllm.v1.kv_cache_interface import (
    HiSparseHotSpec,
    HiSparseResidentSpec,
    KVCacheGroupRole,
    KVCacheGroupSpec,
    KVCacheSpec,
    MLAAttentionSpec,
    SparseCacheRole,
    UniformTypeKVCacheSpecs,
)
from vllm.v1.worker.utils import select_common_block_size

from vllm_iluvatar.ilu_patch import general_patch as p

if TYPE_CHECKING:
    from vllm.model_executor.layers.attention_layer_base import AttentionLayerBase


def _uses_pooled_layout(config, specs):
    if (
        getattr(getattr(config, "attention_config", None), "hisparse_config", None)
        is None
    ):
        return False
    from vllm_iluvatar.models.glm5next.attention import is_glm5next_config

    return is_glm5next_config(config) and any(
        isinstance(spec, MLAAttentionSpec)
        and spec.cache_role is SparseCacheRole.INDEXER
        and spec.tokens_per_state > 1
        for spec in specs.values()
    )


def register():
    p.register_once(__name__, _apply, detail="GLM5Next HiSparse pooled indexer layout")


def _apply():
    from vllm.v1.hisparse import binding, layout

    original_groups = layout.get_hisparse_kv_cache_groups
    original_resolve = binding.resolve_hisparse_specs

    def get_hisparse_kv_cache_groups(vllm_config, kv_cache_spec):
        if _uses_pooled_layout(vllm_config, kv_cache_spec):
            return _pooled_groups(vllm_config, kv_cache_spec)
        return original_groups(vllm_config, kv_cache_spec)

    def resolve_hisparse_specs(vllm_config, kv_cache_spec, attn_layers):
        if _uses_pooled_layout(vllm_config, kv_cache_spec):
            return _resolve_pooled_specs(vllm_config, kv_cache_spec, attn_layers)
        return original_resolve(vllm_config, kv_cache_spec, attn_layers)

    p.rebind_module_func(
        layout, "get_hisparse_kv_cache_groups", get_hisparse_kv_cache_groups
    )
    p.rebind_module_func(binding, "resolve_hisparse_specs", resolve_hisparse_specs)


def _pooled_groups(
    vllm_config: VllmConfig, kv_cache_spec: dict[str, KVCacheSpec]
) -> list[KVCacheGroupSpec] | None:
    """The groups HiSparse allocates: the host source group, then the GPU
    groups sharing one device pool. Derived resident/hot specs in
    `kv_cache_spec` (see `resolve_hisparse_specs`) are laid out again
    from the attention specs they belong to."""
    mla_specs: dict[str, MLAAttentionSpec] = {
        name: spec
        for name, spec in kv_cache_spec.items()
        if isinstance(spec, MLAAttentionSpec)
    }
    other_specs = {
        name: spec
        for name, spec in kv_cache_spec.items()
        if not isinstance(
            spec, (MLAAttentionSpec, HiSparseResidentSpec, HiSparseHotSpec)
        )
    }
    if not mla_specs:
        return None

    from vllm.v1.core.kv_cache_utils import get_kv_cache_groups

    regular_groups = (
        get_kv_cache_groups(vllm_config, other_specs) if other_specs else []
    )
    return _lay_out_hisparse_groups(vllm_config, mla_specs, regular_groups)


def _partition_hisparse_specs(
    specs: dict[str, MLAAttentionSpec],
) -> tuple[dict[str, MLAAttentionSpec], dict[str, MLAAttentionSpec]]:
    if any(
        isinstance(spec, MLAAttentionSpec) and spec.model_version == "deepseek_v4"
        for spec in specs.values()
    ):
        raise ValueError("HiSparse does not support DeepSeek V4.")

    source_specs = {
        name: spec
        for name, spec in specs.items()
        if isinstance(spec, MLAAttentionSpec)
        and spec.cache_role is SparseCacheRole.SPARSE
    }
    indexer_specs = {
        name: spec
        for name, spec in specs.items()
        if isinstance(spec, MLAAttentionSpec)
        and spec.cache_role is SparseCacheRole.INDEXER
    }
    if not source_specs or not indexer_specs:
        raise ValueError("HiSparse requires sparse-MLA and indexer cache specs.")
    return source_specs, indexer_specs


def _lay_out_hisparse_groups(
    vllm_config: VllmConfig,
    mla_specs: dict[str, MLAAttentionSpec],
    regular_groups: list[KVCacheGroupSpec],
) -> list[KVCacheGroupSpec]:
    source_specs, indexer_specs = _partition_hisparse_specs(mla_specs)
    block_sizes = {spec.block_size for spec in source_specs.values()}
    if len(block_sizes) != 1:
        raise ValueError("HiSparse requires one resolved GPU block size.")
    gpu_block_size = block_sizes.pop()

    model_config = vllm_config.model_config
    top_k = model_config.hf_config.index_topk
    kpool = max(spec.tokens_per_state for spec in indexer_specs.values())
    if kpool > 1:
        # Pooled Indexer expands selected pools and appends the partial tail.
        top_k = cdiv(top_k + kpool - 1, 128) * 128
    config = ResolvedHiSparseConfig.from_vllm_config(
        vllm_config,
        top_k,
        gpu_block_size,
    )
    assert config is not None
    indexer_group_spec = UniformTypeKVCacheSpecs.from_specs(
        cast(dict[str, KVCacheSpec], indexer_specs)
    )
    assert indexer_group_spec is not None
    indexer_group = KVCacheGroupSpec(
        list(indexer_specs),
        indexer_group_spec,
        enable_kv_transfer=True,
        role=KVCacheGroupRole.HISPARSE_INDEXER,
    )

    indexer_page = sum(spec.page_size_bytes for spec in indexer_specs.values())
    hot_blocks_per_request = cdiv(config.device_buffer_size, gpu_block_size)
    hot_units: list[list[tuple[str, MLAAttentionSpec]]] = []
    for layer_name, layer_spec in source_specs.items():
        if layer_spec.is_index_group_leader or not hot_units:
            hot_units.append([])
        hot_units[-1].append((f"{layer_name}{HISPARSE_HOT_SUFFIX}", layer_spec))

    resident_groups: list[KVCacheGroupSpec] = []
    hot_groups: list[KVCacheGroupSpec] = []

    def append_hot_group(layers: list[tuple[str, MLAAttentionSpec]]) -> None:
        page_sizes = {spec.page_size_bytes for _, spec in layers}
        if len(page_sizes) != 1:
            raise ValueError(
                "HiSparse hot-cache groups require one page size, got "
                f"{sorted(page_sizes)}."
            )
        page_size = page_sizes.pop()
        names = [name for name, _ in layers]
        resident_groups.append(
            KVCacheGroupSpec(
                [
                    name[: -len(HISPARSE_HOT_SUFFIX)] + HISPARSE_RESIDENT_SUFFIX
                    for name in names
                ],
                HiSparseResidentSpec(
                    block_size=gpu_block_size,
                    page_size=page_size,
                ),
                enable_kv_transfer=False,
            )
        )
        hot_groups.append(
            KVCacheGroupSpec(
                names,
                HiSparseHotSpec(
                    block_size=gpu_block_size,
                    page_size=page_size,
                    blocks_per_request=hot_blocks_per_request,
                ),
                enable_kv_transfer=False,
            )
        )

    current: list[tuple[str, MLAAttentionSpec]] = []
    current_page = 0
    for unit in hot_units:
        unit_page = sum(spec.page_size_bytes for _, spec in unit)
        if current and current_page + unit_page > indexer_page:
            append_hot_group(current)
            current = []
            current_page = 0
        current.extend(unit)
        current_page += unit_page
    if current:
        append_hot_group(current)

    source_group_spec = UniformTypeKVCacheSpecs.from_specs(
        cast(dict[str, KVCacheSpec], source_specs)
    )
    assert source_group_spec is not None
    source_group = KVCacheGroupSpec(
        list(source_specs),
        source_group_spec,
        role=KVCacheGroupRole.HISPARSE_SOURCE,
        host_resident=True,
        enable_kv_transfer=True,
    )
    return [
        source_group,
        indexer_group,
        *resident_groups,
        *hot_groups,
        *regular_groups,
    ]


def _resolve_pooled_specs(
    vllm_config: VllmConfig,
    kv_cache_spec: dict[str, KVCacheSpec],
    attn_layers: Mapping[str, AttentionLayerBase],
) -> dict[str, KVCacheSpec]:
    """Resolve a common kernel block size for HiSparse MLA specs, and add the
    resident/hot specs HiSparse derives from them."""
    mla_specs = {
        name: spec
        for name, spec in kv_cache_spec.items()
        if isinstance(spec, MLAAttentionSpec)
    }
    if not mla_specs:
        return kv_cache_spec
    block_sizes = {spec.block_size for spec in mla_specs.values()}
    if len(block_sizes) != 1:
        raise ValueError("HiSparse requires one scheduler block size.")
    # A pooled indexer keeps one physical MQA page per manager block.
    pooled_indexer_blocks = {
        name: spec.storage_block_size
        for name, spec in mla_specs.items()
        if spec.cache_role is SparseCacheRole.INDEXER
        and spec.tokens_per_state > 1
        and spec.storage_block_size is not None
    }
    backends = [
        attn_layers[name].get_attn_backend()
        for name in mla_specs
        if name not in pooled_indexer_blocks
    ]
    try:
        block_size = select_common_block_size(block_sizes.pop(), backends)
    except ValueError as error:
        raise ValueError(
            "HiSparse requires a GPU block size supported by every sparse "
            f"attention and indexer backend: {error}"
        ) from error
    mla_specs = {
        name: spec.copy_with_new_block_size(pooled_indexer_blocks.get(name, block_size))
        for name, spec in mla_specs.items()
    }
    # The engine has not resolved the layout while collecting worker specs.
    groups = _pooled_groups(vllm_config, mla_specs)
    assert groups is not None
    return (
        kv_cache_spec
        | mla_specs
        | {
            layer_name: group.kv_cache_spec
            for group in groups
            if isinstance(group.kv_cache_spec, (HiSparseResidentSpec, HiSparseHotSpec))
            for layer_name in group.layer_names
        }
    )
