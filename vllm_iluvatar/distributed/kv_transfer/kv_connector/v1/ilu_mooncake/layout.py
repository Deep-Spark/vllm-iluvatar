# SPDX-License-Identifier: Apache-2.0
"""KV cache layouts, paired-scale registration, and key namespaces for Mooncake."""

from __future__ import annotations

import hashlib
import json
import math
import os
from collections.abc import Iterable, Mapping, Sequence
from copy import copy
from dataclasses import dataclass, field
from typing import Any, cast

import numpy as np
import torch
from vllm.distributed import get_pp_group, get_tp_group
from vllm.distributed.kv_transfer.kv_connector.v1.base import (
    KVConnectorMetadata,
    KVConnectorWorkerMetadata,
)
from vllm.logger import init_logger
from vllm.utils.math_utils import cdiv
from vllm.v1.attention.backends.utils import NULL_BLOCK_ID
from vllm.v1.core.kv_cache_utils import BlockHash
from vllm.v1.kv_cache_interface import (
    FullAttentionSpec,
    KVCacheConfig,
    KVCacheGroupSpec,
    KVCacheSpec,
    MambaSpec,
    MLAAttentionSpec,
    SlidingWindowMLASpec,
    UniformTypeKVCacheSpecs,
    group_kernel_blocks,
)

from vllm_iluvatar.distributed.kv_transfer.kv_connector.v1.skip_layers import (
    get_skip_layers,
)
from vllm_iluvatar.models.glm5next.state_layout import (
    STATE_LAYOUT_VERSION,
    is_glm5next_config,
)
from vllm_iluvatar.v1.core.kv_cache_utils import (
    KV_CACHE_GROUP_PP_OWNERS_ATTR as STORE_GROUP_PP_OWNERS_ATTR,
)

from . import logical
from .protocol import TailKeyBoundary

logger = init_logger(__name__)

# Fallback DSv4.1 compressed KV geometry (matches ixformer quantized_kv_format)
# so CPU-only layout planning & unit tests work even without ixformer loaded.
_FALLBACK_QUANT_FORMATS: dict[str, tuple[int, int, int, int]] = {
    # name -> (rows_per_page, scale_groups, payload_bytes, scale_page_bytes) for head_dim=512
    "i4g32": (256, 16, 256, 8192),
    "i8g64": (128, 8, 512, 2048),
}


@dataclass(frozen=True)
class _QuantFormatFallback:
    name: str
    rows: int
    groups: int
    payload_row_bytes: int
    scale_bytes_per_page: int

    def rows_per_page(self, head_dim: int = 512) -> int:
        assert head_dim == 512
        return self.rows

    def scale_groups(self, head_dim: int = 512) -> int:
        assert head_dim == 512
        return self.groups

    def payload_bytes(self, head_dim: int = 512) -> int:
        assert head_dim == 512
        return self.payload_row_bytes

    def scale_page_bytes(self, head_dim: int = 512) -> int:
        assert head_dim == 512
        return self.scale_bytes_per_page


def _resolve_dsv41_quant_format(fmt_name: str) -> Any:
    try:
        from ixformer.inference.functions.models.deepseek_v41.kv.common.quantized_kv_format import (
            resolve_quant_format,
        )

        return resolve_quant_format(fmt_name)
    except ImportError:
        if fmt_name not in _FALLBACK_QUANT_FORMATS:
            raise ValueError(
                f"Unsupported compressed KV format: {fmt_name!r}"
            ) from None
        rows, groups, payload_b, scale_b = _FALLBACK_QUANT_FORMATS[fmt_name]
        return _QuantFormatFallback(fmt_name, rows, groups, payload_b, scale_b)


def _is_dense_row(row: torch.Tensor) -> bool:
    if row.numel() == 0:
        return True
    strides = row.stride()
    shapes = row.shape
    if any(s < 0 for s in strides):
        return False
    extent = 1 + sum((sz - 1) * st for sz, st in zip(shapes, strides) if sz > 0)
    return extent == row.numel()


class BlobBlockHashes(Sequence[BlockHash]):
    """Zero-copy view over concatenated fixed-width block hashes."""

    def __init__(self, blob: memoryview | bytes, hash_len: int) -> None:
        self._blob = memoryview(blob)
        self._hash_len = hash_len
        self._n = len(self._blob) // hash_len if hash_len > 0 else 0

    def __len__(self) -> int:
        return self._n

    def __getitem__(self, idx: int | slice) -> Any:
        if isinstance(idx, slice):
            return [self[i] for i in range(*idx.indices(self._n))]
        if idx < 0:
            idx += self._n
        if not 0 <= idx < self._n:
            raise IndexError(idx)
        off = idx * self._hash_len
        return BlockHash(bytes(self._blob[off : off + self._hash_len]))


class _CompactChunkHashList(Sequence[BlockHash]):
    """Maps ``block_size`` chunks to the last constituent ``hash_block_size`` digest."""

    def __init__(
        self,
        block_hashes: Sequence[BlockHash],
        hash_block_size: int,
        target_block_size: int,
    ) -> None:
        if target_block_size % hash_block_size != 0:
            raise ValueError(
                f"target_block_size ({target_block_size}) must be divisible by "
                f"hash_block_size ({hash_block_size})"
            )
        self.block_hashes = block_hashes
        self.scale_factor = target_block_size // hash_block_size

    def __len__(self) -> int:
        return len(self.block_hashes) // self.scale_factor

    def __getitem__(self, idx: int | slice) -> Any:
        n = len(self)
        if isinstance(idx, slice):
            return [self[i] for i in range(*idx.indices(n))]
        if idx < 0:
            idx += n
        if not 0 <= idx < n:
            raise IndexError(idx)
        return self.block_hashes[idx * self.scale_factor + self.scale_factor - 1]


def chunk_hashes_for_block_size(
    block_hashes: Sequence[BlockHash],
    hash_block_size: int,
    block_size: int,
) -> Sequence[BlockHash]:
    if block_size == hash_block_size:
        return block_hashes
    return _CompactChunkHashList(block_hashes, hash_block_size, block_size)


def resolve_store_tp_size(extra_config: Mapping[str, Any]) -> int | None:
    """Resolve optional shared Store TP size across heterogeneous TP instances."""
    if extra_config.get("enable_store_tp_lcm") is True:
        prefill_tp_sizes = extra_config.get("prefill_tp_sizes")
        if not isinstance(prefill_tp_sizes, list) or not prefill_tp_sizes:
            return None
        if any(
            type(tp_size) is not int or tp_size <= 0 for tp_size in prefill_tp_sizes
        ):
            return None
        return math.lcm(*prefill_tp_sizes)

    store_tp_size = extra_config.get("store_tp_size")
    return store_tp_size if type(store_tp_size) is int and store_tp_size > 0 else None


def _resolve_pp_layer_bounds(vllm_config: Any) -> list[list[int]]:
    parallel = vllm_config.parallel_config
    pp_size = int(getattr(parallel, "pipeline_parallel_size", 1))
    if pp_size <= 1:
        return [[0, 0]]

    try:
        from vllm_iluvatar.v1.worker.prefill_state.configuration import (
            config_pipeline_bounds,
        )

        bounds = config_pipeline_bounds(vllm_config)
        return [[int(a), int(b)] for a, b in bounds]
    except Exception:
        pass

    partition_env = os.getenv("VLLM_PP_LAYER_PARTITION", "").strip()
    if partition_env:
        counts = [int(x.strip()) for x in partition_env.split(",") if x.strip()]
        if len(counts) == pp_size:
            cursor = 0
            out: list[list[int]] = []
            for count in counts:
                out.append([cursor, cursor + count])
                cursor += count
            return out

    model_cfg = getattr(vllm_config, "model_config", None)
    if model_cfg is not None and hasattr(model_cfg, "get_layers_start_end_indices"):
        try:
            tp_size = int(getattr(parallel, "tensor_parallel_size", 1))
            bounds_list: list[list[int]] = []
            for stage in range(pp_size):
                stage_parallel = copy(parallel)
                stage_parallel.rank = stage * tp_size
                start, end = model_cfg.get_layers_start_end_indices(stage_parallel)
                bounds_list.append([int(start), int(end)])
            return bounds_list
        except Exception:
            pass

    return [[stage, stage + 1] for stage in range(pp_size)]


def _mooncake_indexer_kv_dtype(vllm_config: Any) -> str:
    """Indexer dtype factor for Mooncake identity; match the live model path."""
    from vllm_iluvatar.v1.attention.backends.mla.ilu_indexer import (
        indexer_kv_dtype_for_config,
    )

    return indexer_kv_dtype_for_config(vllm_config)


def _single_spec_sig(
    spec: KVCacheSpec,
    vllm_config: Any,
    tp_size: int,
    extra_namespace: str,
    *,
    include_state_shapes: bool,
) -> dict[str, Any]:
    page_bytes = int(spec.page_size_bytes)
    if (
        extra_namespace
        and tp_size > 1
        and isinstance(spec, FullAttentionSpec)
        and not isinstance(spec, (MLAAttentionSpec, SlidingWindowMLASpec))
        and "store_format:tp_shared_mqa" not in extra_namespace
    ):
        model_cfg = getattr(vllm_config, "model_config", None)
        get_total_heads = getattr(model_cfg, "get_total_num_kv_heads", None)
        local_heads = spec.num_kv_heads
        head_shards = tp_size
        if callable(get_total_heads) and local_heads:
            total_heads = int(get_total_heads())
            if total_heads >= local_heads and total_heads % local_heads == 0:
                head_shards = total_heads // local_heads
        page_bytes *= head_shards
    dtypes = getattr(spec, "dtypes", None)
    sig = {
        "bs": int(spec.block_size),
        "ps": page_bytes,
        "dt": [str(d) for d in dtypes]
        if dtypes is not None
        else str(getattr(spec, "dtype", "")),
        "tps": str(getattr(spec, "tokens_per_state", 1)),
    }
    if isinstance(spec, MambaSpec):
        if is_glm5next_config(vllm_config):
            from vllm.model_executor.layers.mamba.mamba_utils import (
                get_conv_state_layout,
            )

            # Store persists the whole local checkpoint in allocation order. Its
            # key must distinguish both axis orders, including square conv shapes.
            sig["glm_state_layout"] = {
                "version": STATE_LAYOUT_VERSION,
                "conv_axes": get_conv_state_layout(),
                "shapes": spec.shapes,
                "dtypes": sig["dt"],
            }
        elif include_state_shapes:
            sig["shapes"] = spec.shapes
    return sig


def _json_digest(value: Any) -> bytes:
    return hashlib.sha256(
        json.dumps(value, sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).digest()


def _gather_pp_layout_digests(digest: bytes, pp_size: int) -> list[str]:
    local = torch.tensor(list(digest), dtype=torch.uint8, device="cpu")
    stages = [torch.empty_like(local) for _ in range(pp_size)]
    torch.distributed.all_gather(stages, local, group=get_pp_group().cpu_group)
    return [bytes(stage.tolist()).hex() for stage in stages]


def compute_store_topology_namespace(
    vllm_config: Any,
    kv_cache_config: KVCacheConfig,
    *,
    hash_block_size: int,
    extra_namespace: str = "",
) -> str:
    """Compute a deterministic, process-invariant topology & KV-format namespace.

    Identical across independent 2P / xP Prefill instances (single-node or
    multi-node) when model, TP/PP/PCP/DCP geometry, PP layer bounds, cache
    dtype, group block sizes, and Iluvatar KV quantization formats match;
    strictly disjoint when any layout-affecting dimension differs.
    """
    parallel = vllm_config.parallel_config
    cache_cfg = getattr(vllm_config, "cache_config", None)
    tp_size = int(getattr(parallel, "tensor_parallel_size", 1))
    pp_size = int(getattr(parallel, "pipeline_parallel_size", 1))
    pcp_size = int(getattr(parallel, "prefill_context_parallel_size", 1))
    dcp_size = int(getattr(parallel, "decode_context_parallel_size", 1))

    cache_dtype = str(getattr(cache_cfg, "cache_dtype", "auto"))
    layout_name = "default"
    if kv_cache_config.kv_cache_layout:
        layout_name = getattr(
            kv_cache_config.kv_cache_layout,
            "name",
            str(kv_cache_config.kv_cache_layout),
        )
    elif cache_cfg is not None and callable(
        getattr(cache_cfg, "get_resolved_kv_cache_layout", None)
    ):
        resolved = cache_cfg.get_resolved_kv_cache_layout()
        layout_name = getattr(resolved, "name", str(resolved))

    # The upstream planner preserves group types even on a stage with no
    # local members. Every rank in the PP group takes the same branch.
    has_uniform = any(
        isinstance(group.kv_cache_spec, UniformTypeKVCacheSpecs)
        for group in kv_cache_config.kv_cache_groups
    )

    def single_spec_sig(spec: KVCacheSpec) -> dict[str, Any]:
        return _single_spec_sig(
            spec,
            vllm_config,
            tp_size,
            extra_namespace,
            include_state_shapes=has_uniform,
        )

    group_specs_sig: list[dict[str, Any]] = []
    for group in kv_cache_config.prefix_cacheable_groups:
        spec = group.kv_cache_spec
        if not isinstance(spec, UniformTypeKVCacheSpecs):
            group_specs_sig.append(single_spec_sig(spec))
            continue
        # Store packs members in layer_names order. On an empty stage the
        # upstream projection retains the global spec but owns no payload.
        members = {
            name: json.dumps(
                single_spec_sig(spec.kv_cache_specs[name]),
                sort_keys=True,
                separators=(",", ":"),
            )
            for name in group.layer_names
        }
        formats = sorted(set(members.values()))
        format_ids = {fmt: i for i, fmt in enumerate(formats)}
        group_specs_sig.append(
            {
                "bs": int(spec.block_size),
                "uniform_specs": formats,
                "layers": [(name, format_ids[fmt]) for name, fmt in members.items()],
            }
        )
    pp_bounds = _resolve_pp_layer_bounds(vllm_config)

    from vllm_iluvatar import envs as ilu_envs
    from vllm_iluvatar.models.deepseek_v41.compressed_kv import raw_main_kv_format_name

    ilu_kv_factors = {
        "ds41_compressed_kv": raw_main_kv_format_name(vllm_config),
        "ds41_indexer_layout": ilu_envs.VLLM_ILU_DS41_INDEXER_KV_LAYOUT or "legacy",
        # Match the live indexer resolver for this model (V41/DS4 vs GLM5Next).
        "ds4_indexer_dtype": _mooncake_indexer_kv_dtype(vllm_config),
    }

    identity = {
        "v": 2,
        "tp": tp_size if not extra_namespace else 0,
        "pp": pp_size,
        "pcp": pcp_size,
        "dcp": dcp_size,
        "pp_bounds": pp_bounds,
        "cache_dtype": cache_dtype,
        "layout": layout_name,
        "group_specs": group_specs_sig,
        "hash_block_size": int(hash_block_size),
        "ilu": ilu_kv_factors,
        "extra": extra_namespace,
    }
    # Joining the actual projections also distinguishes an extra same-spec MTP
    # layer on the last stage. Only a SHA-256 per stage crosses the PP group
    # once at worker startup; lookup and transfer need no communication here.
    if pp_size > 1 and has_uniform:
        local_digest = _json_digest(group_specs_sig)
        stage_digests = _gather_pp_layout_digests(local_digest, pp_size)
        if any(stage != local_digest.hex() for stage in stage_digests):
            identity["group_specs"] = {"pp_stages": stage_digests}
    digest = _json_digest(identity).hex()[:16]
    if extra_namespace:
        return f"{extra_namespace}@ilu_mc_v1:{digest}"
    return f"@ilu_mc_v1:{digest}"


def _extract_layer_id(layer_name: str) -> int | None:
    marker = ".layers."
    idx = layer_name.find(marker)
    if idx >= 0:
        rest = layer_name[idx + len(marker) :]
        head = rest.split(".", 1)[0]
        if head.isdigit():
            return int(head)
    if layer_name.startswith("layers."):
        head = layer_name.split(".", 2)[1]
        if head.isdigit():
            return int(head)
    return None


def resolve_group_pp_owners(
    vllm_config: Any,
    kv_cache_config: KVCacheConfig,
    store_group_ids: Sequence[int],
) -> tuple[tuple[int, ...], ...]:
    """Determine which PP stages own non-empty KV layers for each store group.

    On non-uniform PP models such as DeepSeek-V4.1-Flash (PP=8 with
    ``kv_source_layer_ids=[2, 8, 14, 20]``), only a subset of PP stages own
    Ratio-2 or Ratio-1 main/indexer KV layers. Rank-0 prefix lookup must query
    only the owning PP stages for each group rather than ``range(pp_size)``.
    """
    parallel = vllm_config.parallel_config
    pp_size = int(getattr(parallel, "pipeline_parallel_size", 1))
    if pp_size <= 1:
        return tuple((0,) for _ in store_group_ids)

    propagated = getattr(kv_cache_config, STORE_GROUP_PP_OWNERS_ATTR, None)
    if propagated is not None and len(propagated) == len(
        kv_cache_config.kv_cache_groups
    ):
        return tuple(tuple(int(r) for r in propagated[gid]) for gid in store_group_ids)

    extra = (
        getattr(vllm_config.kv_transfer_config, "kv_connector_extra_config", None) or {}
    )
    explicit = extra.get("group_pp_owners")
    if isinstance(explicit, Sequence) and len(explicit) == len(store_group_ids):
        return tuple(tuple(int(r) for r in owners) for owners in explicit)

    # Fallback: map global layer indices onto PP bounds when layer names carry indices.
    pp_bounds = _resolve_pp_layer_bounds(vllm_config)
    all_stages = tuple(range(pp_size))
    inferred: list[tuple[int, ...]] = []
    for gid in store_group_ids:
        group = kv_cache_config.kv_cache_groups[gid]
        layer_ids = [
            lid
            for name in group.layer_names
            if (lid := _extract_layer_id(name)) is not None
        ]
        if (
            layer_ids
            and len(pp_bounds) == pp_size
            and pp_bounds != [[s, s + 1] for s in range(pp_size)]
        ):
            owners = tuple(
                stage
                for stage, (start, end) in enumerate(pp_bounds)
                if any(start <= lid < end for lid in layer_ids)
            )
            if owners:
                inferred.append(owners)
                continue
        inferred.append(all_stages)
    return tuple(inferred)


@dataclass
class KeyMetadata:
    """Metadata encoded in every Mooncake Store object key."""

    model_name: str
    tp_rank: int
    pcp_rank: int
    dcp_rank: int
    pp_rank: int
    group_id: int = 0
    cache_prefix: str = ""
    store_namespace: str = ""


def build_pool_key_prefix(
    key_metadata: KeyMetadata,
    *,
    tp_rank: int | None = None,
    pcp_rank: int | None = None,
    dcp_rank: int | None = None,
    pp_rank: int | None = None,
) -> str:
    prefix = f"{key_metadata.cache_prefix}@" if key_metadata.cache_prefix else ""
    return (
        f"{prefix}"
        f"{key_metadata.model_name}"
        f"{key_metadata.store_namespace}"
        f"@tp_rank:{key_metadata.tp_rank if tp_rank is None else tp_rank}"
        f"@pcp{key_metadata.pcp_rank if pcp_rank is None else pcp_rank}"
        f"@dcp{key_metadata.dcp_rank if dcp_rank is None else dcp_rank}"
        f"@pp_rank:{key_metadata.pp_rank if pp_rank is None else pp_rank}"
        f"@group:{key_metadata.group_id}"
    )


def build_pool_key_string(key_prefix: str, chunk_hash: str) -> str:
    return f"{key_prefix}@{chunk_hash}"


StoreShardId = int
# Physical ranks encoded in a rank-local key: (TP, PCP, DCP, PP).
RankNamespace = tuple[int, int, int, int]


@dataclass(frozen=True)
class StoreRegion:
    """Physical memory region and per-block stride/payload for one plane."""

    plane: str
    layer: str
    storage_addr: int
    storage_nbytes: int
    base_addr: int
    block_stride_bytes: int
    page_bytes: int


def _coalesce_adjacent_regions(
    regions: Sequence[StoreRegion],
) -> tuple[StoreRegion, ...]:
    """Merge contiguous per-layer slices inside one block sharing the same stride."""
    if len(regions) <= 1:
        return tuple(regions)
    merged: list[StoreRegion] = [regions[0]]
    for cur in regions[1:]:
        prev = merged[-1]
        if (
            cur.plane == prev.plane
            and cur.storage_addr == prev.storage_addr
            and cur.storage_nbytes == prev.storage_nbytes
            and cur.block_stride_bytes == prev.block_stride_bytes
            and cur.base_addr == prev.base_addr + prev.page_bytes
            and (prev.base_addr - prev.storage_addr) % prev.block_stride_bytes
            + prev.page_bytes
            + cur.page_bytes
            <= prev.block_stride_bytes
        ):
            merged[-1] = StoreRegion(
                plane=prev.plane,
                layer=f"{prev.layer}+{cur.layer}",
                storage_addr=prev.storage_addr,
                storage_nbytes=prev.storage_nbytes,
                base_addr=prev.base_addr,
                block_stride_bytes=prev.block_stride_bytes,
                page_bytes=prev.page_bytes + cur.page_bytes,
            )
        else:
            merged.append(cur)
    return tuple(merged)


def _has_dsv41_paired_pages(kv_cache_config: KVCacheConfig) -> bool:
    from vllm_iluvatar.models.deepseek_v41.compressed_kv import (
        is_quantized_main_spec,
        layer_specs,
    )
    from vllm_iluvatar.models.deepseek_v41.indexer_kv import is_split_indexer_spec

    specs = layer_specs(kv_cache_config.kv_cache_groups)
    return any(
        is_quantized_main_spec(spec) or is_split_indexer_spec(spec)
        for spec in specs.values()
    )


def _plan_dsv41_paired_group_regions(
    kv_cache_config: KVCacheConfig,
    store_group_ids: Sequence[int],
    kv_caches: Mapping[str, Any],
    forward_context: Mapping[str, Any] | None,
    kv_cache_scales: Mapping[str, torch.Tensor] | None = None,
    *,
    coalesce: bool = True,
    honor_skip_layers: bool = False,
    storage_by_addr: dict[int, torch.UntypedStorage] | None = None,
) -> tuple[list[tuple[StoreRegion, ...]], list[tuple[int, int]]]:
    """Plan payload + FP16 main_scale + FP32 index_scale regions per store group."""
    from vllm_iluvatar.models.deepseek_v41.compressed_kv import (
        is_quantized_main_spec,
        layer_specs,
        plan_scale_layout,
    )
    from vllm_iluvatar.models.deepseek_v41.indexer_kv import plan_indexer_scales

    skip_layers = get_skip_layers() if honor_skip_layers else frozenset()
    specs = layer_specs(kv_cache_config.kv_cache_groups)
    main_formats = {
        spec.cache_dtype_str for spec in specs.values() if is_quantized_main_spec(spec)
    }
    if len(main_formats) > 1:
        raise ValueError(f"Worker cannot mix main KV quant formats: {main_formats}")

    main_layout = (
        plan_scale_layout(
            kv_cache_config, _resolve_dsv41_quant_format(next(iter(main_formats)))
        )
        if main_formats
        else None
    )
    index_layout = plan_indexer_scales(kv_cache_config)

    payload_placements: dict[str, tuple[int, int, int]] = {}
    for tensor in kv_cache_config.kv_cache_tensors:
        for pos, name in enumerate(tensor.layers):
            if name not in specs:
                continue
            payload_placements[name] = (
                tensor.offset + pos * tensor.layer_stride,
                tensor.block_stride,
                specs[name].page_size_bytes,
            )

    num_blocks = kv_cache_config.num_blocks
    storage_registry: dict[int, int] = {}

    def _resolve_scale_tensor(layer_name: str) -> torch.Tensor:
        if kv_cache_scales is not None and layer_name in kv_cache_scales:
            scale = kv_cache_scales[layer_name]
            if isinstance(scale, torch.Tensor):
                return scale
        if forward_context is not None and layer_name in forward_context:
            scale = getattr(forward_context[layer_name], "kv_cache_scales", None)
            if isinstance(scale, torch.Tensor):
                return scale
        raise ValueError(f"{layer_name}: missing paired kv_cache_scales tensor")

    def _bind_region(
        plane: str,
        layer_name: str,
        source: torch.Tensor,
        offset_bytes: int,
        stride_bytes: int,
        page_bytes: int,
    ) -> StoreRegion:
        if offset_bytes < 0 or page_bytes <= 0 or stride_bytes < page_bytes:
            raise ValueError(
                f"{layer_name}: invalid {plane} geometry "
                f"(offset={offset_bytes}, stride={stride_bytes}, page={page_bytes})"
            )
        physical = group_kernel_blocks(source, num_blocks)
        elem = source.element_size()
        actual_offset = physical.storage_offset() * elem
        actual_stride = physical.stride(0) * elem
        if actual_offset != offset_bytes or actual_stride != stride_bytes:
            raise ValueError(
                f"{layer_name}: {plane} tensor view (offset={actual_offset}, "
                f"stride={actual_stride}) differs from planned ({offset_bytes}, {stride_bytes})"
            )
        if not physical[0].is_contiguous() or physical[0].numel() * elem != page_bytes:
            raise ValueError(f"{layer_name}: {plane} kernel block is not dense")
        storage = source.untyped_storage()
        s_addr = int(storage.data_ptr())
        s_len = int(storage.nbytes())
        if storage_by_addr is not None:
            storage_by_addr[s_addr] = storage
        prev_len = storage_registry.get(s_addr)
        if prev_len is None:
            storage_registry[s_addr] = s_len
        elif prev_len != s_len:
            raise ValueError(
                f"{layer_name}: inconsistent storage lengths at {s_addr:#x}: "
                f"{prev_len} vs {s_len}"
            )
        return StoreRegion(
            plane=plane,
            layer=layer_name,
            storage_addr=s_addr,
            storage_nbytes=s_len,
            base_addr=s_addr + offset_bytes,
            block_stride_bytes=stride_bytes,
            page_bytes=page_bytes,
        )

    per_group_regions: list[tuple[StoreRegion, ...]] = []
    for gid in store_group_ids:
        group = kv_cache_config.kv_cache_groups[gid]
        seen_keys: set[tuple[str, int, int, int, int]] = set()
        group_list: list[StoreRegion] = []
        for name in group.layer_names:
            if name in skip_layers or name not in kv_caches:
                continue
            off, stride, page = payload_placements[name]
            payload_storage_ptr = int(kv_caches[name].untyped_storage().data_ptr())
            key = ("payload", payload_storage_ptr, off, stride, page)
            if key not in seen_keys:
                seen_keys.add(key)
                group_list.append(
                    _bind_region("payload", name, kv_caches[name], off, stride, page)
                )

            if main_layout is not None and name in main_layout.placements:
                mp = main_layout.placements[name]
                m_off = mp.offset_elements * 2
                m_stride = mp.block_stride_elements * mp.blocks_per_page * 2
                m_page = mp.rows * mp.groups * mp.blocks_per_page * 2
                scale_tensor = _resolve_scale_tensor(name)
                m_storage_ptr = int(scale_tensor.untyped_storage().data_ptr())
                m_key = ("main_scale", m_storage_ptr, m_off, m_stride, m_page)
                if m_key not in seen_keys:
                    seen_keys.add(m_key)
                    group_list.append(
                        _bind_region(
                            "main_scale",
                            name,
                            scale_tensor,
                            m_off,
                            m_stride,
                            m_page,
                        )
                    )

            if name in index_layout.placements:
                ip = index_layout.placements[name]
                i_off = ip.offset * 4
                i_stride = ip.rows_per_manager_block * 4
                i_page = ip.rows_per_manager_block * 4
                scale_tensor = _resolve_scale_tensor(name)
                i_storage_ptr = int(scale_tensor.untyped_storage().data_ptr())
                i_key = ("index_scale", i_storage_ptr, i_off, i_stride, i_page)
                if i_key not in seen_keys:
                    seen_keys.add(i_key)
                    group_list.append(
                        _bind_region(
                            "index_scale",
                            name,
                            scale_tensor,
                            i_off,
                            i_stride,
                            i_page,
                        )
                    )

        per_group_regions.append(
            _coalesce_adjacent_regions(group_list) if coalesce else tuple(group_list)
        )

    registrations = list(storage_registry.items())
    return per_group_regions, registrations


def _iter_cache_tensors(value: Any) -> tuple[torch.Tensor, ...]:
    if isinstance(value, torch.Tensor):
        return (value,) if value.numel() > 0 else ()
    if isinstance(value, (list, tuple)):
        return tuple(t for t in value if isinstance(t, torch.Tensor) and t.numel() > 0)
    return ()


def _layer_spec_for_group(group: KVCacheGroupSpec, layer_name: str) -> KVCacheSpec:
    spec = group.kv_cache_spec
    if isinstance(spec, UniformTypeKVCacheSpecs):
        return spec.kv_cache_specs.get(layer_name, spec)
    return spec


def _use_dsv41_strict_paired_planner(
    kv_cache_config: KVCacheConfig,
    store_group_ids: Sequence[int],
    kv_caches: Mapping[str, Any],
) -> bool:
    """Use the legacy DSv4.1 strict single-tensor paired planner only for non-hybrid pools."""
    if not _has_dsv41_paired_pages(kv_cache_config):
        return False
    if not getattr(kv_cache_config, "kv_cache_tensors", None):
        return False
    from vllm_iluvatar.models.deepseek_v41.compressed_kv import (
        _has_hybrid_state_specs,
        layer_specs,
    )

    specs = layer_specs(kv_cache_config.kv_cache_groups)
    if _has_hybrid_state_specs(specs):
        return False
    for gid in store_group_ids:
        group = kv_cache_config.kv_cache_groups[gid]
        for layer_name in group.layer_names:
            val = kv_caches.get(layer_name)
            if val is not None and not isinstance(val, torch.Tensor):
                return False
    return True


def plan_group_store_regions(
    kv_cache_config: KVCacheConfig,
    store_group_ids: Sequence[int],
    kv_caches: Mapping[str, Any],
    forward_context: Mapping[str, Any] | None = None,
    kv_cache_scales: Mapping[str, torch.Tensor] | None = None,
    *,
    coalesce: bool = True,
    honor_skip_layers: bool = False,
    storage_by_addr: dict[int, torch.UntypedStorage] | None = None,
) -> tuple[list[tuple[StoreRegion, ...]], list[tuple[int, int]]]:
    """Plan per-group Mooncake transfer regions and unique buffer registrations.

    Handles:
      - DeepSeek-V4.1-Flash paired quantized main KV + FP16 scales and split
        INT8 indexer KV + FP32 scales (including PP forwarder replicas across
        rank-symmetric Prefill instances when ``honor_skip_layers=False``).
      - Hybrid Mamba + compressed MLA (e.g. GLM-5.3-Flash ``i4g32``/``i8g64``
        with 34 KDA tuple states + compact FP16 main_scale planes).
      - Standard MHA / GQA / MQA / MLA (single tensor or K/V tuple).
      - Non-uniform PP where a worker rank owns empty ``layer_names`` in some
        or all ``store_group_ids``.
    """
    if _use_dsv41_strict_paired_planner(kv_cache_config, store_group_ids, kv_caches):
        return _plan_dsv41_paired_group_regions(
            kv_cache_config,
            store_group_ids,
            kv_caches,
            forward_context,
            kv_cache_scales,
            coalesce=coalesce,
            honor_skip_layers=honor_skip_layers,
            storage_by_addr=storage_by_addr,
        )

    from vllm_iluvatar.models.deepseek_v41.compressed_kv import (
        is_quantized_main_spec,
        layer_specs,
        plan_compact_scale_layout,
    )
    from vllm_iluvatar.models.deepseek_v41.indexer_kv import (
        is_split_indexer_spec,
        plan_indexer_scales,
    )

    all_specs = layer_specs(kv_cache_config.kv_cache_groups)
    main_formats = {
        spec.cache_dtype_str
        for spec in all_specs.values()
        if is_quantized_main_spec(spec)
    }
    if len(main_formats) > 1:
        raise ValueError(f"Worker cannot mix main KV quant formats: {main_formats}")
    has_tensors = bool(getattr(kv_cache_config, "kv_cache_tensors", None))
    compact_main_layout = (
        plan_compact_scale_layout(
            kv_cache_config, _resolve_dsv41_quant_format(next(iter(main_formats)))
        )
        if main_formats and has_tensors
        else None
    )
    split_index_layout = (
        plan_indexer_scales(kv_cache_config)
        if has_tensors
        and any(is_split_indexer_spec(spec) for spec in all_specs.values())
        else None
    )

    def _resolve_scale_tensor(layer_name: str) -> torch.Tensor:
        if kv_cache_scales is not None and layer_name in kv_cache_scales:
            scale = kv_cache_scales[layer_name]
            if isinstance(scale, torch.Tensor):
                return scale
        if forward_context is not None and layer_name in forward_context:
            scale = getattr(forward_context[layer_name], "kv_cache_scales", None)
            if isinstance(scale, torch.Tensor):
                return scale
        raise ValueError(f"{layer_name}: missing paired kv_cache_scales tensor")

    skip_layers = get_skip_layers() if honor_skip_layers else frozenset()
    storage_registry: dict[int, int] = {}
    per_group_regions: list[tuple[StoreRegion, ...]] = []

    def _append_paired_scale_region(
        plane: str,
        layer_name: str,
        scale_tensor: torch.Tensor,
        num_blocks: int,
        seen_group_regions: set[tuple[str, int, int, int]],
        group_list: list[StoreRegion],
        expected_geometry: tuple[int, int, int] | None = None,
    ) -> None:
        scale_phys = group_kernel_blocks(scale_tensor, num_blocks)
        s_elem = scale_phys.element_size()
        if not scale_phys[0].is_contiguous():
            raise ValueError(f"{layer_name}: {plane} kernel block is not dense")
        s_storage = scale_tensor.untyped_storage()
        s_addr = int(s_storage.data_ptr())
        s_len = int(s_storage.nbytes())
        if storage_by_addr is not None:
            storage_by_addr[s_addr] = s_storage
        prev_len = storage_registry.get(s_addr)
        if prev_len is None:
            storage_registry[s_addr] = s_len
        elif prev_len != s_len:
            raise ValueError(
                f"{layer_name}: inconsistent storage lengths at {s_addr:#x}: "
                f"{prev_len} vs {s_len}"
            )
        r_addr = int(scale_phys.data_ptr())
        r_stride = int(scale_phys.stride(0) * s_elem)
        r_page = int(scale_phys[0].numel() * s_elem)
        if expected_geometry is not None:
            exp_off, exp_stride, exp_page = expected_geometry
            actual_off = int(scale_phys.storage_offset() * s_elem)
            if actual_off != exp_off or r_stride != exp_stride or r_page != exp_page:
                raise ValueError(
                    f"{layer_name}: {plane} tensor view (offset={actual_off}, "
                    f"stride={r_stride}, page={r_page}) differs from planned "
                    f"({exp_off}, {exp_stride}, {exp_page})"
                )
        if r_stride < r_page or r_page <= 0:
            raise ValueError(
                f"{layer_name}: invalid {plane} stride/page ({r_stride} < {r_page})"
            )
        r_key = (plane, r_addr, r_stride, r_page)
        if r_key not in seen_group_regions:
            seen_group_regions.add(r_key)
            group_list.append(
                StoreRegion(
                    plane=plane,
                    layer=layer_name,
                    storage_addr=s_addr,
                    storage_nbytes=storage_registry[s_addr],
                    base_addr=r_addr,
                    block_stride_bytes=r_stride,
                    page_bytes=r_page,
                )
            )

    for gid in store_group_ids:
        group = kv_cache_config.kv_cache_groups[gid]
        is_host = bool(getattr(group, "host_resident", False))
        num_blocks = (
            int(kv_cache_config.hisparse_host_num_blocks)
            if is_host and kv_cache_config.hisparse_host_num_blocks is not None
            else int(kv_cache_config.num_blocks)
        )

        seen_group_regions: set[tuple[str, int, int, int]] = set()
        group_list: list[StoreRegion] = []

        for layer_name in group.layer_names:
            if layer_name in skip_layers or layer_name not in kv_caches:
                continue
            spec = _layer_spec_for_group(group, layer_name)
            raw_tensors = _iter_cache_tensors(kv_caches[layer_name])
            for sub_idx, raw in enumerate(raw_tensors):
                cache = (
                    raw
                    if isinstance(spec, MambaSpec) or raw.ndim < 2
                    else group_kernel_blocks(raw, num_blocks)
                )
                elem = cache.element_size()
                storage = cache.untyped_storage()
                s_addr = int(storage.data_ptr())
                s_len = int(storage.nbytes())
                if storage_by_addr is not None:
                    storage_by_addr[s_addr] = storage
                if is_host and s_len == 0:
                    s_addr = int(cache.data_ptr())
                    s_len = int(cache.nbytes)

                prev_len = storage_registry.get(s_addr)
                if prev_len is None:
                    storage_registry[s_addr] = s_len
                elif prev_len != s_len:
                    storage_registry[s_addr] = max(prev_len, s_len)

                if cache.ndim >= 2 and not _is_dense_row(cache[0]):
                    # Split non-dense head views (e.g., separate K/V views strided on dim 1)
                    for head_idx in range(cache.shape[1]):
                        head_cache = cache[:, head_idx]
                        if not _is_dense_row(head_cache[0]):
                            raise ValueError(
                                f"{layer_name}[{sub_idx}] head {head_idx} is not dense"
                            )
                        r_addr = int(head_cache.data_ptr())
                        r_stride = int(head_cache.stride(0) * elem)
                        r_page = int(head_cache[0].numel() * elem)
                        r_key = ("payload", r_addr, r_stride, r_page)
                        if r_key not in seen_group_regions:
                            seen_group_regions.add(r_key)
                            group_list.append(
                                StoreRegion(
                                    plane="payload",
                                    layer=f"{layer_name}.h{head_idx}",
                                    storage_addr=s_addr,
                                    storage_nbytes=storage_registry[s_addr],
                                    base_addr=r_addr,
                                    block_stride_bytes=r_stride,
                                    page_bytes=r_page,
                                )
                            )
                    continue

                r_addr = int(cache.data_ptr())
                if cache.ndim == 1:
                    r_page = int(spec.page_size_bytes)
                    r_stride = r_page
                else:
                    r_stride = int(cache.stride(0) * elem)
                    r_page = int(cache[0].numel() * elem)

                if r_stride < r_page or r_page <= 0:
                    raise ValueError(
                        f"{layer_name}[{sub_idx}]: invalid stride/page "
                        f"({r_stride} < {r_page})"
                    )
                r_key = ("payload", r_addr, r_stride, r_page)
                if r_key not in seen_group_regions:
                    seen_group_regions.add(r_key)
                    group_list.append(
                        StoreRegion(
                            plane="payload",
                            layer=layer_name
                            if len(raw_tensors) == 1
                            else f"{layer_name}.{sub_idx}",
                            storage_addr=s_addr,
                            storage_nbytes=storage_registry[s_addr],
                            base_addr=r_addr,
                            block_stride_bytes=r_stride,
                            page_bytes=r_page,
                        )
                    )

            if is_quantized_main_spec(spec):
                scale_tensor = _resolve_scale_tensor(layer_name)
                expected = None
                if (
                    compact_main_layout is not None
                    and layer_name in compact_main_layout.placements
                ):
                    mp = compact_main_layout.placements[layer_name]
                    expected = (
                        mp.offset_elements * 2,
                        mp.block_stride_elements * mp.blocks_per_page * 2,
                        mp.rows * mp.groups * mp.blocks_per_page * 2,
                    )
                _append_paired_scale_region(
                    "main_scale",
                    layer_name,
                    scale_tensor,
                    num_blocks,
                    seen_group_regions,
                    group_list,
                    expected,
                )
            elif is_split_indexer_spec(spec):
                scale_tensor = _resolve_scale_tensor(layer_name)
                expected = None
                if (
                    split_index_layout is not None
                    and layer_name in split_index_layout.placements
                ):
                    ip = split_index_layout.placements[layer_name]
                    expected = (
                        ip.offset * 4,
                        ip.rows_per_manager_block * 4,
                        ip.rows_per_manager_block * 4,
                    )
                _append_paired_scale_region(
                    "index_scale",
                    layer_name,
                    scale_tensor,
                    num_blocks,
                    seen_group_regions,
                    group_list,
                    expected,
                )

        per_group_regions.append(
            _coalesce_adjacent_regions(group_list) if coalesce else tuple(group_list)
        )

    return per_group_regions, list(storage_registry.items())


class StoreLayout:
    """Base store payload layout for one KV-cache group on one worker rank."""

    def __init__(
        self,
        metadata: KeyMetadata,
        block_size: int,
        hash_block_size: int,
    ) -> None:
        self.metadata = metadata
        self.block_size = block_size
        self.hash_block_size = hash_block_size

    @property
    def local_shard_ids(self) -> tuple[StoreShardId, ...]:
        raise NotImplementedError

    @property
    def put_shard_ids(self) -> tuple[StoreShardId, ...]:
        return self.local_shard_ids

    @property
    def has_regions(self) -> bool:
        raise NotImplementedError

    def key_for(self, shard_id: StoreShardId, chunk_hash: BlockHash) -> str:
        raise NotImplementedError

    def lookup_key_prefixes(
        self,
        rank_namespaces: Sequence[RankNamespace],
    ) -> tuple[str, ...]:
        raise NotImplementedError

    def prepare_values(
        self,
        chunks: Sequence[tuple[int, int]],
        block_ids: Sequence[int],
        shard_ids: Sequence[StoreShardId],
    ) -> tuple[list[list[int]], list[list[int]], list[int]]:
        raise NotImplementedError

    def prepare_value_for_block(self, block_id: int) -> tuple[list[int], list[int]]:
        raise NotImplementedError


class GroupStoreLayout(StoreLayout):
    """Per-group strided + paired-scale store layout (distinguishes stride from page_bytes)."""

    def __init__(
        self,
        metadata: KeyMetadata,
        block_size: int,
        hash_block_size: int,
    ) -> None:
        super().__init__(metadata, block_size, hash_block_size)
        self._key_prefix = build_pool_key_prefix(metadata)
        self._regions: tuple[StoreRegion, ...] = ()
        self._base_addrs = np.empty((0,), dtype=np.uint64)
        self._block_strides = np.empty((0,), dtype=np.uint64)
        self._page_bytes = np.empty((0,), dtype=np.uint64)

    @property
    def local_shard_ids(self) -> tuple[StoreShardId, ...]:
        return (0,)

    @property
    def has_regions(self) -> bool:
        return len(self._base_addrs) > 0

    @property
    def regions(self) -> tuple[StoreRegion, ...]:
        return self._regions

    @property
    def bytes_per_block(self) -> int:
        return int(self._page_bytes.sum()) if len(self._page_bytes) else 0

    def bind_regions(self, regions: Sequence[StoreRegion]) -> None:
        self._regions = tuple(regions)
        self._base_addrs = np.asarray(
            [r.base_addr for r in self._regions], dtype=np.uint64
        )
        self._block_strides = np.asarray(
            [r.block_stride_bytes for r in self._regions], dtype=np.uint64
        )
        self._page_bytes = np.asarray(
            [r.page_bytes for r in self._regions], dtype=np.uint64
        )

    def key_for(self, shard_id: StoreShardId, chunk_hash: BlockHash) -> str:
        assert shard_id == 0
        return build_pool_key_string(self._key_prefix, chunk_hash.hex())

    def lookup_key_prefixes(
        self,
        rank_namespaces: Sequence[RankNamespace],
    ) -> tuple[str, ...]:
        return tuple(
            build_pool_key_prefix(
                self.metadata,
                tp_rank=tp_rank,
                pcp_rank=pcp_rank,
                dcp_rank=dcp_rank,
                pp_rank=pp_rank,
            )
            for tp_rank, pcp_rank, dcp_rank, pp_rank in rank_namespaces
        )

    def prepare_values(
        self,
        chunks: Sequence[tuple[int, int]],
        block_ids: Sequence[int],
        shard_ids: Sequence[StoreShardId],
    ) -> tuple[list[list[int]], list[list[int]], list[int]]:
        if not chunks or not self.has_regions:
            return [], [], []
        assert len(chunks) == len(shard_ids) and all(s == 0 for s in shard_ids)

        n = len(chunks)
        starts = np.fromiter((c[0] for c in chunks), dtype=np.int64, count=n)
        spans = np.fromiter((c[1] for c in chunks), dtype=np.int64, count=n) - starts
        assert np.all(spans % self.hash_block_size == 0)
        assert np.all(spans <= self.block_size)

        bids = np.fromiter(
            (block_ids[i] for i in (starts // self.block_size).tolist()),
            dtype=np.uint64,
            count=n,
        )
        addrs = self._base_addrs[None, :] + bids[:, None] * self._block_strides[None, :]
        sizes = np.broadcast_to(self._page_bytes[None, :], (n, len(self._page_bytes)))
        return (
            addrs.tolist(),
            sizes.tolist(),
            [int(x) for x in bids.tolist()],
        )

    def prepare_value_for_block(self, block_id: int) -> tuple[list[int], list[int]]:
        if not self.has_regions:
            return [], []
        bid = int(block_id)
        return (
            [
                int(base + bid * stride)
                for base, stride in zip(
                    self._base_addrs.tolist(),
                    self._block_strides.tolist(),
                    strict=True,
                )
            ],
            [int(page) for page in self._page_bytes.tolist()],
        )


class LogicalStoreLayout(StoreLayout):
    """Read every local replica, but publish each main/indexer pair at its source."""

    def __init__(
        self,
        db: ChunkedTokenDatabase,
        members: Sequence[logical.Member],
        planes: Mapping[str, Sequence[StoreRegion]],
        manifest: logical.Manifest,
        required: tuple[str, ...],
    ) -> None:
        super().__init__(db.metadata, db.block_size, db.hash_block_size)
        self.members = tuple(members)
        self._required = required
        self._prefixes = tuple(
            manifest.prefixes[logical.member_key(m)] for m in members
        )
        self._put_ids = tuple(i for i, m in enumerate(members) if not m.replica)
        self._parts = tuple(planes.values())
        self._ids = tuple(range(len(self._parts)))

    @property
    def prefixes(self) -> tuple[str, ...]:
        return self._prefixes

    @property
    def local_shard_ids(self) -> tuple[StoreShardId, ...]:
        return self._ids

    @property
    def put_shard_ids(self) -> tuple[StoreShardId, ...]:
        return self._put_ids

    @property
    def has_regions(self) -> bool:
        return bool(self._parts)

    def key_for(self, shard_id: StoreShardId, chunk_hash: BlockHash) -> str:
        return build_pool_key_string(self._prefixes[shard_id], chunk_hash.hex())

    def shard_bytes(self, shard_id: StoreShardId) -> int:
        return sum(r.page_bytes for r in self._parts[shard_id])

    def lookup_key_prefixes(
        self, rank_namespaces: Sequence[RankNamespace]
    ) -> tuple[str, ...]:
        return self._required

    def prepare_values(
        self,
        chunks: Sequence[tuple[int, int]],
        block_ids: Sequence[int],
        shard_ids: Sequence[StoreShardId],
    ) -> tuple[list[list[int]], list[list[int]], list[int]]:
        addrs, sizes, bids = [], [], []
        for (start, end), shard in zip(chunks, shard_ids, strict=True):
            if start < 0 or start % self.block_size or end - start != self.block_size:
                raise ValueError("logical Store requires complete aligned pages")
            bid = block_ids[start // self.block_size]
            if bid == NULL_BLOCK_ID:
                raise ValueError("logical Store cannot transfer a null block")
            regions = self._parts[shard]
            row = [r.base_addr + bid * r.block_stride_bytes for r in regions]
            if bid < 0 or any(
                a + r.page_bytes > r.storage_addr + r.storage_nbytes
                for a, r in zip(row, regions, strict=True)
            ):
                raise ValueError("logical Store page outside registered storage")
            addrs.append(row)
            sizes.append([r.page_bytes for r in regions])
            bids.append(bid)
        return addrs, sizes, bids


def _tp_kv_placement(
    vllm_config: Any, spec: KVCacheSpec, tp_size: int, tp_rank: int
) -> tuple[int, int]:
    """Return (shards, shard) for one local TP copy of a logical page.

    MLA main/indexer caches and their scales are replicated across TP and use
    one logical shard. Dense KV heads split across TP become distinct logical
    shards; differing shard counts isolate namespaces instead of mixing pages.
    """
    if tp_size <= 1:
        return 1, 0
    model_cfg = getattr(vllm_config, "model_config", None)
    use_mla = bool(getattr(model_cfg, "use_mla", False))
    is_mla_spec = type(spec).__name__ in (
        "MLAAttentionSpec",
        "SlidingWindowMLASpec",
    )
    if use_mla or is_mla_spec:
        total_kv_heads = 1
    else:
        getter = getattr(model_cfg, "get_total_num_kv_heads", None)
        if callable(getter):
            total_kv_heads = int(getter())
        else:
            total_kv_heads = int(getattr(spec, "num_kv_heads", 1) or 1)
    total_kv_heads = max(1, total_kv_heads)
    replicas = max(1, tp_size // total_kv_heads)
    if tp_size % replicas:
        raise ValueError("unsupported TP KV sharding geometry")
    shards = tp_size // replicas
    if total_kv_heads % shards:
        raise ValueError("unsupported TP KV head sharding geometry")
    return shards, tp_rank // replicas


@dataclass(frozen=True)
class PreparedLogicalLayouts:
    """Local logical Store layout projection validated before TP/PP exchange."""

    sources: tuple[int, ...]
    planes: tuple[dict[str, list[StoreRegion]], ...]
    local_projection: tuple[tuple[Any, ...], ...]
    tp_size: int
    pp_size: int
    tp_cpu_group: Any


def prepare_logical_layouts(
    vllm_config: Any,
    groups: Sequence[KVCacheGroupSpec],
    per_group: Sequence[Sequence[StoreRegion]],
) -> PreparedLogicalLayouts:
    """Validate and build local logical Store projections without collectives."""
    from ..logical_kv_capability import resolve_logical_kv_capability

    capability = resolve_logical_kv_capability(vllm_config)
    if (
        capability is None
        or not capability.supports_logical_store
        or capability.layout is None
        or not getattr(capability.layout, "kv_source_layers", ())
    ):
        raise ValueError(
            "logical Store requires a model-declared logical KV capability"
        )

    parallel = vllm_config.parallel_config
    pp_size = int(getattr(parallel, "pipeline_parallel_size", 1) or 1)
    tp_size = int(getattr(parallel, "tensor_parallel_size", 1) or 1)
    tp_rank = 0
    tp_cpu_group = None
    if tp_size > 1:
        tp_group = get_tp_group()
        if int(getattr(tp_group, "world_size", 0)) != tp_size:
            raise ValueError("TP logical Store group size mismatch")
        tp_rank = int(tp_group.rank_in_group)
        tp_cpu_group = tp_group.cpu_group

    sources = tuple(int(layer) for layer in capability.layout.kv_source_layers)
    skipped = get_skip_layers()
    planes: list[dict[str, list[StoreRegion]]] = []
    local: list[tuple[Any, ...]] = []
    for group, regions in zip(groups, per_group, strict=True):
        by_name: dict[str, list[StoreRegion]] = {}
        for r in regions:
            by_name.setdefault(r.layer, []).append(r)
        if set(by_name) != set(group.layer_names):
            raise ValueError("missing logical Store KV layer")
        members = []
        for name, parts in by_name.items():
            spec = _layer_spec_for_group(group, name)
            if len(parts) != 2 or parts[0].plane != "payload":
                raise ValueError(f"{name}: expected a payload and its scale")
            shards, shard = _tp_kv_placement(vllm_config, spec, tp_size, tp_rank)
            forwarder = name in skipped
            replicas = tp_size // shards
            replica = forwarder or tp_rank != shard * replicas
            members.append(
                logical.member(
                    name,
                    sources,
                    replica,
                    spec.block_size,
                    spec.tokens_per_state,
                    str(spec.dtype),
                    spec.cache_dtype_str,
                    {p.plane: p.page_bytes for p in parts},
                    shards=shards,
                    shard=shard,
                    forwarder=forwarder,
                )
            )
        local.append(tuple(members))
        planes.append(by_name)

    return PreparedLogicalLayouts(
        sources=sources,
        planes=tuple(planes),
        local_projection=tuple(local),
        tp_size=tp_size,
        pp_size=pp_size,
        tp_cpu_group=tp_cpu_group,
    )


def bind_logical_layouts(
    vllm_config: Any,
    groups: Sequence[KVCacheGroupSpec],
    databases: Sequence[ChunkedTokenDatabase],
    per_group: Sequence[Sequence[StoreRegion]],
    revision: str,
    *,
    prepared: PreparedLogicalLayouts | None = None,
) -> None:
    """Only names and page formats are exchanged. No addresses leave the rank."""
    if prepared is None:
        prepared = prepare_logical_layouts(vllm_config, groups, per_group)
    sources = prepared.sources
    planes = prepared.planes
    local = prepared.local_projection
    tp_size = prepared.tp_size
    pp_size = prepared.pp_size
    tp_cpu_group = prepared.tp_cpu_group

    local_projection = local
    if tp_size > 1:
        tp_views: list[Any] = [None] * tp_size
        torch.distributed.all_gather_object(
            tp_views, local_projection, group=tp_cpu_group
        )
        if len(tp_views) != tp_size or any(
            not isinstance(view, tuple) or len(view) != len(local) for view in tp_views
        ):
            raise ValueError("incomplete TP logical Store layout exchange")
        names = [[m.page.name for m in members] for members in local]
        for view in tp_views:
            if [[m.page.name for m in members] for members in view] != names:
                raise ValueError("TP ranks reported different logical Store groups")
        stage_members = tuple(
            tuple(m for view in tp_views for m in view[g]) for g in range(len(local))
        )
    else:
        stage_members = local_projection
        tp_views = [local_projection]

    stages = [stage_members] * pp_size
    if pp_size > 1:
        torch.distributed.all_gather_object(
            stages, stage_members, group=get_pp_group().cpu_group
        )
        if len(stages) != pp_size:
            raise ValueError("incomplete PP logical Store layout exchange")
    meta = databases[0].metadata
    manifest = logical.build_manifest(
        stages,
        sources,
        model=meta.model_name,
        revision=revision,
        cache_prefix=meta.cache_prefix,
        hash_size=databases[0].hash_block_size,
        hash_algo=str(vllm_config.cache_config.prefix_caching_hash_algo),
    )
    for db, members, group_planes, required in zip(
        databases, local, planes, manifest.required, strict=True
    ):
        db.metadata.store_namespace = manifest.namespace
        db.store_layout = LogicalStoreLayout(
            db,
            members,
            group_planes,
            manifest,
            required,
        )
    logger.info(
        "Mooncake logical layout %s: %d source pages, %d groups",
        manifest.namespace,
        len(manifest.prefixes),
        len(groups),
    )


class TPShardedStoreLayout(StoreLayout):
    """Store layout shared across divisible TP sizes for dense FullAttention."""

    store_format: str

    @classmethod
    def shared_namespace(cls, store_tp_size: int, pp_size: int) -> str:
        return (
            f"@store_tp:{store_tp_size}@store_pp:{pp_size}"
            f"@store_format:{cls.store_format}"
        )

    def __init__(
        self,
        metadata: KeyMetadata,
        block_size: int,
        hash_block_size: int,
        local_tp_size: int,
        store_tp_size: int,
        tp_rank: int,
        num_kv_heads: int,
    ) -> None:
        super().__init__(metadata, block_size, hash_block_size)
        self.shards_per_rank = store_tp_size // local_tp_size
        first_shard = tp_rank * self.shards_per_rank
        self.store_shard_ids = tuple(
            range(first_shard, first_shard + self.shards_per_rank)
        )
        self.store_tp_size = store_tp_size
        self.heads_per_store_shard = num_kv_heads // store_tp_size
        self.local_num_kv_heads = num_kv_heads // local_tp_size
        self._shard_key_prefixes = {
            shard_id: build_pool_key_prefix(metadata, tp_rank=shard_id)
            for shard_id in self.store_shard_ids
        }
        self._shard_addr_bases = np.empty((self.shards_per_rank, 0), dtype=np.uint64)
        self._shard_block_strides = np.empty((self.shards_per_rank, 0), dtype=np.uint64)
        self._shard_sizes = np.empty((self.shards_per_rank, 0), dtype=np.uint64)

    @property
    def local_shard_ids(self) -> tuple[StoreShardId, ...]:
        return self.store_shard_ids

    @property
    def has_regions(self) -> bool:
        return self._shard_addr_bases.shape[1] > 0

    def key_for(self, shard_id: StoreShardId, chunk_hash: BlockHash) -> str:
        return build_pool_key_string(
            self._shard_key_prefixes[shard_id], chunk_hash.hex()
        )

    def lookup_key_prefixes(
        self,
        rank_namespaces: Sequence[RankNamespace],
    ) -> tuple[str, ...]:
        pp_ranks = sorted({namespace[3] for namespace in rank_namespaces})
        return tuple(
            build_pool_key_prefix(self.metadata, tp_rank=shard_id, pp_rank=pp_rank)
            for shard_id in range(self.store_tp_size)
            for pp_rank in pp_ranks
        )

    def _has_packed_strides(
        self, head_stride: int, token_stride: int, content_bytes: int
    ) -> bool:
        raise NotImplementedError

    def _shard_segments(
        self, head_start: int, head_stride: int, token_stride: int, content_bytes: int
    ) -> Iterable[tuple[int, int]]:
        raise NotImplementedError

    def register_kv_caches(
        self,
        kv_caches: Sequence[torch.Tensor],
        num_blocks: int,
    ) -> None:
        templates: list[tuple[list[int], list[int], list[int]]] = [
            ([], [], []) for _ in range(self.shards_per_rank)
        ]
        for cache in kv_caches:
            if cache.ndim != 4 or tuple(cache.shape[:3]) != (
                num_blocks,
                self.local_num_kv_heads,
                self.block_size,
            ):
                raise ValueError(
                    "TP-shared Mooncake store requires packed KV caches with "
                    "logical shape (num_blocks, local_kv_heads, block_size, content)"
                )
            element_size = cache.element_size()
            block_stride, head_stride, token_stride, content_stride = (
                stride * element_size for stride in cache.stride()
            )
            content_bytes = cache.shape[3] * element_size
            if content_stride != element_size or not self._has_packed_strides(
                head_stride, token_stride, content_bytes
            ):
                raise ValueError(
                    f"TP-shared Mooncake store requires packed {self.store_format} KV layout"
                )
            for local_shard, (addr_bases, block_strides, sizes) in enumerate(templates):
                head_start = local_shard * self.heads_per_store_shard
                for offset, size in self._shard_segments(
                    head_start, head_stride, token_stride, content_bytes
                ):
                    addr_bases.append(int(cache.data_ptr()) + offset)
                    block_strides.append(block_stride)
                    sizes.append(size)

        self._shard_addr_bases = np.asarray([t[0] for t in templates], dtype=np.uint64)
        self._shard_block_strides = np.asarray(
            [t[1] for t in templates], dtype=np.uint64
        )
        self._shard_sizes = np.asarray([t[2] for t in templates], dtype=np.uint64)

    def prepare_values(
        self,
        chunks: Sequence[tuple[int, int]],
        block_ids: Sequence[int],
        shard_ids: Sequence[StoreShardId],
    ) -> tuple[list[list[int]], list[list[int]], list[int]]:
        if not chunks or not self.has_regions:
            return [], [], []
        if len(chunks) != len(shard_ids):
            raise ValueError("Each Store chunk must have one shard ID")

        count = len(chunks)
        starts = np.fromiter((c[0] for c in chunks), dtype=np.int64, count=count)
        ends = np.fromiter((c[1] for c in chunks), dtype=np.int64, count=count)
        if np.any(ends - starts != self.block_size):
            raise ValueError("TP-shared Mooncake store requires full KV blocks")

        first_shard = self.store_shard_ids[0]
        local_shards = np.fromiter(
            (s - first_shard for s in shard_ids), dtype=np.int64, count=count
        )
        if np.any(local_shards < 0) or np.any(local_shards >= self.shards_per_rank):
            raise ValueError("Store shard is not owned by this TP rank")
        chunk_block_ids = np.fromiter(
            (block_ids[idx] for idx in (starts // self.block_size).tolist()),
            dtype=np.uint64,
            count=count,
        )
        addr_bases = self._shard_addr_bases[local_shards]
        block_strides = self._shard_block_strides[local_shards]
        addrs = addr_bases + chunk_block_ids[:, None] * block_strides
        sizes = self._shard_sizes[local_shards]
        return (
            addrs.tolist(),
            sizes.tolist(),
            [int(x) for x in chunk_block_ids.tolist()],
        )

    def prepare_value_for_block(self, block_id: int) -> tuple[list[int], list[int]]:
        raise RuntimeError(
            "prepare_value_for_block requires rank-local GroupStoreLayout"
        )


class LBHNCStoreLayout(TPShardedStoreLayout):
    store_format = "tp_shared_lbhnc"

    def _has_packed_strides(
        self, head_stride: int, token_stride: int, content_bytes: int
    ) -> bool:
        return (
            token_stride == content_bytes
            and head_stride == self.block_size * content_bytes
        )

    def _shard_segments(
        self, head_start: int, head_stride: int, token_stride: int, content_bytes: int
    ) -> Iterable[tuple[int, int]]:
        yield head_start * head_stride, self.heads_per_store_shard * head_stride


class LBNHCStoreLayout(TPShardedStoreLayout):
    store_format = "tp_shared_lbnhc"

    def _has_packed_strides(
        self, head_stride: int, token_stride: int, content_bytes: int
    ) -> bool:
        return (
            head_stride == content_bytes
            and token_stride == self.local_num_kv_heads * content_bytes
        )

    def _shard_segments(
        self, head_start: int, head_stride: int, token_stride: int, content_bytes: int
    ) -> Iterable[tuple[int, int]]:
        for token_idx in range(self.block_size):
            yield (
                token_idx * token_stride + head_start * head_stride,
                self.heads_per_store_shard * content_bytes,
            )


def store_put_step_rank(tp_rank: int, group_id: int, put_step: int) -> int:
    """Return the absolute chunk residue written by this TP rank."""
    return (tp_rank + group_id) % put_step


class ChunkedTokenDatabase:
    """Enumerates logical token chunks, hashes, and multi-buffer descriptors."""

    def __init__(
        self,
        metadata: KeyMetadata,
        block_size: int,
        hash_block_size: int | None = None,
        store_layout: StoreLayout | None = None,
    ) -> None:
        self.metadata = metadata
        self.block_size = block_size
        self.hash_block_size = hash_block_size or block_size
        if self.block_size % self.hash_block_size != 0:
            raise ValueError(
                f"block_size ({self.block_size}) must be a multiple of "
                f"hash_block_size ({self.hash_block_size})"
            )
        self.store_layout: StoreLayout = store_layout or GroupStoreLayout(
            metadata, block_size, self.hash_block_size
        )

    def _group_layout(self) -> GroupStoreLayout:
        if not isinstance(self.store_layout, GroupStoreLayout):
            raise RuntimeError("Operation requires GroupStoreLayout")
        return self.store_layout

    def key_for(self, chunk_hash: BlockHash) -> str:
        return self._group_layout().key_for(0, chunk_hash)

    def prepare_value_for_block(self, block_id: int) -> tuple[list[int], list[int]]:
        return self._group_layout().prepare_value_for_block(block_id)

    def process_tokens(
        self,
        token_len: int,
        block_hashes: Sequence[BlockHash],
        mask_num: int = 0,
        *,
        chunk_mask: Sequence[bool] | None = None,
        put_step: int = 1,
        put_step_rank: int = 0,
    ) -> Iterable[tuple[int, int, BlockHash]]:
        assert put_step > 0
        if not block_hashes or token_len <= 0:
            return
        assert token_len % self.hash_block_size == 0
        assert token_len // self.hash_block_size <= len(block_hashes)
        start_chunk = max(0, cdiv(mask_num, self.block_size))
        max_chunks = cdiv(token_len, self.block_size)
        if chunk_mask is not None:
            max_chunks = min(max_chunks, start_chunk + len(chunk_mask))
        for chunk_id in range(start_chunk, max_chunks):
            if chunk_mask is not None and not chunk_mask[chunk_id - start_chunk]:
                continue
            if chunk_id % put_step != put_step_rank:
                continue
            start_idx = chunk_id * self.block_size
            end_idx = min(start_idx + self.block_size, token_len)
            h = block_hashes[end_idx // self.hash_block_size - 1]
            yield start_idx, end_idx, h


@dataclass
class LoadSpec:
    """Specification for loading KV cache blocks from Mooncake Store."""

    vllm_cached_tokens: int
    kvpool_cached_tokens: int
    can_load: bool
    token_len: int = 0
    tail_key_boundaries: tuple[TailKeyBoundary, ...] = ()


@dataclass
class RequestTracker:
    """Tracks per-request state across scheduler steps."""

    req_id: str
    token_len: int
    allocated_block_ids: tuple[list[int], ...]
    num_saved_tokens: int = 0
    token_ids: list[int] | None = None
    has_pending_offload: bool = False
    prefill_end_tokens: int = 0
    shared_prefix_boundary: int = 0
    failed_logical_load: bool = False
    failed_logical_request: Any = None

    def reset(self) -> None:
        self.token_len = 0
        self.allocated_block_ids = ()
        self.num_saved_tokens = 0
        self.token_ids = None
        self.has_pending_offload = False
        self.prefill_end_tokens = 0
        self.shared_prefix_boundary = 0
        self.failed_logical_load = False
        self.failed_logical_request = None

    def update(self, new_block_ids: tuple[list[int], ...] | list[int]) -> None:
        if isinstance(new_block_ids, list):
            new_block_ids = (new_block_ids,)
        if len(new_block_ids) != len(self.allocated_block_ids):
            raise ValueError(
                f"Group count mismatch: tracker has "
                f"{len(self.allocated_block_ids)} groups, update has {len(new_block_ids)}"
            )
        for existing, new in zip(self.allocated_block_ids, new_block_ids, strict=True):
            if new:
                existing.extend(new)


@dataclass
class ReqMeta:
    """Per-request metadata passed from Scheduler to Worker."""

    req_id: str
    token_len_chunk: int
    block_ids: tuple[list[int], ...]
    block_hashes: list[BlockHash]

    can_save: bool | None = None
    load_spec: LoadSpec | None = None
    current_event: Any = None

    token_ids: list[int] | None = None
    token_ids_start: int = 0
    num_prompt_tokens: int | None = None
    shared_prefix_boundary: int = 0
    store_job_id: int | None = None
    boundary_state_offloads: list[tuple[int, int, int]] | None = None
    # Decode-only metadata contains just one complete, rebased scheduler block.
    # Hashes remain the original chained prefix hashes at absolute positions.
    writeback_start: int | None = None

    @staticmethod
    def from_request_tracker(
        tracker: RequestTracker,
        block_size: int,
        load_spec: LoadSpec | None = None,
        skip_save: bool | None = False,
        block_hashes: Sequence[BlockHash] | None = None,
        *,
        hash_block_size: int | None = None,
        max_tokens_to_save: int | None = None,
    ) -> ReqMeta | None:
        resolved_hashes = list(block_hashes) if block_hashes is not None else []
        input_token_len = tracker.token_len
        if max_tokens_to_save is not None:
            input_token_len = min(input_token_len, max_tokens_to_save)
        effective_hash_block_size = hash_block_size or block_size
        keyed_tokens = len(resolved_hashes) * effective_hash_block_size

        token_ids_start = tracker.num_saved_tokens
        chunk_boundary = cdiv(token_ids_start + 1, block_size) * block_size
        num_tokens_to_save = (
            min(input_token_len, keyed_tokens) // block_size * block_size
        )

        skip_save = bool(skip_save) or num_tokens_to_save < chunk_boundary
        effective_load = (
            load_spec if (load_spec is not None and load_spec.can_load) else None
        )
        if effective_load is not None:
            skip_save = True
        if skip_save and effective_load is None:
            return None

        if not skip_save:
            tracker.num_saved_tokens = num_tokens_to_save

        token_ids = None
        if tracker.token_ids and not skip_save:
            token_ids = tracker.token_ids[token_ids_start:num_tokens_to_save]

        return ReqMeta(
            req_id=tracker.req_id,
            token_len_chunk=num_tokens_to_save,
            block_ids=tuple(list(b) for b in tracker.allocated_block_ids),
            can_save=not skip_save,
            load_spec=effective_load,
            block_hashes=resolved_hashes,
            token_ids=token_ids,
            token_ids_start=token_ids_start,
            num_prompt_tokens=tracker.prefill_end_tokens,
            shared_prefix_boundary=tracker.shared_prefix_boundary,
        )


@dataclass
class MooncakeStoreWorkerMetadata(KVConnectorWorkerMetadata):
    """Maps ``store_job_id`` to worker ranks that finished reading its blocks.

    ``completed_by`` preserves reporter identity so duplicate or replayed
    reports from one worker cannot satisfy another worker's quorum. Legacy
    producers that only populate ``completed_saves`` keep count semantics.
    """

    completed_saves: dict[int, int] = field(default_factory=dict)
    completed_by: dict[int, tuple[str, ...]] = field(default_factory=dict)

    def aggregate(
        self, other: KVConnectorWorkerMetadata
    ) -> MooncakeStoreWorkerMetadata:
        other_meta = cast(MooncakeStoreWorkerMetadata, other)
        jobs = (
            set(self.completed_saves)
            | set(other_meta.completed_saves)
            | set(self.completed_by)
            | set(other_meta.completed_by)
        )
        for store_job_id in jobs:
            reports = (self, other_meta)
            if any(store_job_id in r.completed_by for r in reports) and any(
                store_job_id in r.completed_saves and store_job_id not in r.completed_by
                for r in reports
            ):
                raise RuntimeError("mixed named and legacy Store acknowledgements")
            ids = tuple(
                dict.fromkeys(
                    (
                        *self.completed_by.get(store_job_id, ()),
                        *other_meta.completed_by.get(store_job_id, ()),
                    )
                )
            )
            if ids:
                self.completed_by[store_job_id] = ids
                self.completed_saves[store_job_id] = len(ids)
            else:
                self.completed_saves[store_job_id] = self.completed_saves.get(
                    store_job_id, 0
                ) + other_meta.completed_saves.get(store_job_id, 0)
        return self


class MooncakeStoreConnectorMetadata(KVConnectorMetadata):
    """Metadata passed from Scheduler to Worker on each step."""

    def __init__(
        self,
        unfinished_request_ids: set[str],
        preempted_req_ids: set[str],
    ) -> None:
        self.requests: list[ReqMeta] = []
        self.unfinished_request_ids = set(unfinished_request_ids)
        self.preempted_req_ids = set(preempted_req_ids)

    def add_request(self, req_meta: ReqMeta) -> None:
        self.requests.append(req_meta)
