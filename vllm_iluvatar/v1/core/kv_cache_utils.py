# SPDX-License-Identifier: Apache-2.0
"""Corresponds to: vllm/v1/core/kv_cache_utils.py

ILU override implementations for attention quantization (Int8 KV cache
scale) and FP8 wire staging.

Target   : vllm.v1.core.kv_cache_utils.get_kv_cache_config_from_groups
           vllm.v1.core.kv_cache_utils._pool_bytes_per_block
Baseline : v0.31.0 (db9527a468)
Why      : Iluvatar attention quantization Int8 support -- for allocating
           KV cache scales and adjusting the num gpu blocks.
How      : Account for per-layer KV, V and scale storage in both the initial
           plan and the shrink loop. MLA INT8 places scales in a contiguous
           tail after all KV pages. Flash KINT8 and KVINT8 use separate
           buffers for V and scales. Neither layout changes the KV strides.

           get_kv_cache_configs keeps the community planner and shrink loop;
           an outer FP8 wrapper supplies registration-order metadata and
           resizes the worker-only wire plan after community re-planning.
           Scratch reservation is tracked per worker layer-set count so the
           shrink re-plan stays ``num_blocks = available // pool`` even when
           outer wrappers copy or narrow ``kv_cache_groups``.
Scope    : only active when attention quantization is enabled
           (VLLM_ILU_FLASH_ATTN_QUANT_TYPE / VLLM_ILU_MLA_ATTN_QUANT_TYPE);
           see ilu_patch/general_patches/kv_cache/patch_kv_cache_utils.py.
Remove   : When upstream supports int8 kv cache quantization.

FP8 wire planning is enabled only for configured IluNixl producers. The
scheduler planner stays the community function. Its wrapper only drops a
worker-only wire plan copied onto the scheduler config.
"""

from __future__ import annotations

from collections import Counter, defaultdict
from collections.abc import Callable, Sequence
from contextvars import ContextVar
from dataclasses import dataclass, field, replace
from functools import wraps
from typing import Any

from vllm import envs
from vllm.config import VllmConfig
from vllm.logger import init_logger
from vllm.v1.core import kv_cache_utils
from vllm.v1.core.kv_cache_utils import (
    compute_layout_strides,
    may_override_num_blocks,
)
from vllm.v1.kv_cache_interface import (
    CircularBufferSpec,
    FullAttentionSpec,
    KVCacheConfig,
    KVCacheGroupSpec,
    KVCacheSpec,
    KVCacheTensor,
    MLAAttentionSpec,
    SlidingWindowMLASpec,
    SlidingWindowSpec,
    UniformTypeKVCacheSpecs,
)

from vllm_iluvatar.distributed.kv_transfer.kv_connector.v1.ilu_nixl.fp8_layout import (
    FP8_WIRE_SCRATCH_BUFFER_COUNT,
    build_fp8_ds_mla_wire_config,
    get_fp8_ds_mla_wire_groups,
    get_fp8_wire_scratch_blocks,
    packed_bytes_per_block,
    use_fp8_ds_mla_wire_staging,
)
from vllm_iluvatar.distributed.kv_transfer.kv_connector.v1.ilu_nixl_common.fp8_hetero.wire_layout import (
    build_wire_config as build_push_wire_config,
)
from vllm_iluvatar.distributed.kv_transfer.kv_connector.v1.ilu_nixl_common.fp8_hetero.wire_layout import (
    get_wire_groups as get_push_wire_groups,
)
from vllm_iluvatar.distributed.kv_transfer.kv_connector.v1.ilu_nixl_common.fp8_hetero.wire_layout import (
    use_host_staging_wire,
)
from vllm_iluvatar.distributed.kv_transfer.kv_connector.v1.ilu_nixl_common.fp8_hetero.wire_layout import (
    wire_scratch_bytes as push_wire_scratch_bytes,
)

logger = init_logger(__name__)

origin_get_kv_cache_config_from_groups = kv_cache_utils.get_kv_cache_config_from_groups
origin_get_kv_cache_bytes_per_block = kv_cache_utils._get_kv_cache_bytes_per_block
origin_pool_bytes_per_block = kv_cache_utils._pool_bytes_per_block

_SCALE_KV_SPEC_TYPES = (
    FullAttentionSpec,
    SlidingWindowSpec,
    MLAAttentionSpec,
    SlidingWindowMLASpec,
)


def _layers_by_spec(group: KVCacheGroupSpec) -> defaultdict[KVCacheSpec, list[str]]:
    """Group a cache group's layer names by their concrete KVCacheSpec."""
    group_spec = group.kv_cache_spec
    layers_by_spec: defaultdict[KVCacheSpec, list[str]] = defaultdict(list)
    if isinstance(group_spec, UniformTypeKVCacheSpecs):
        for layer_name, spec in group_spec.kv_cache_specs.items():
            layers_by_spec[spec].append(layer_name)
    elif group.layer_names:
        layers_by_spec[group_spec].extend(group.layer_names)
    return layers_by_spec


def _scale_bytes_for_spec(spec: KVCacheSpec) -> int:
    """Return scale_page_size_bytes for a spec, or 0 if it is not scale-aware."""
    if not isinstance(spec, _SCALE_KV_SPEC_TYPES):
        return 0
    return getattr(spec, "scale_page_size_bytes", 0) or 0


def _ilu_scale_per_block_total(kv_cache_groups: list[KVCacheGroupSpec]) -> int:
    """Total per-block scale bytes across all scale-bearing spec-regions.

    Scale is PER-LAYER: each layer in a packed tensor owns its K-scale page,
    so a spec-region's contribution is ``scale_page * len(layer_names)``.
    """
    total = 0
    for group in kv_cache_groups:
        for spec, layer_names in _layers_by_spec(group).items():
            scale_page = _scale_bytes_for_spec(spec)
            total += scale_page * len(layer_names)
    return total


def _ilu_v_per_block_total(kv_cache_groups: list[KVCacheGroupSpec]) -> int:
    """Total per-block V bytes for KINT8 (flash) specs, where V is allocated
    as a SEPARATE dense bf16 buffer per layer (not in the V2 backing buffer,
    which holds K only). Each such layer contributes
    ``num_heads * block_size * head_size_v * 2`` (bf16) per block, so a
    spec-region contributes that times ``len(layer_names)``. This must be
    included in the num_blocks divisor so num_blocks reflects the real
    total memory (K in V2 + V separate + scale separate), otherwise num_blocks
    is over-sized (K-only is small) and the per-layer V buffers OOM.
    """
    total = 0
    for group in kv_cache_groups:
        for spec, layer_names in _layers_by_spec(group).items():
            if not (
                isinstance(spec, (FullAttentionSpec, SlidingWindowSpec))
                and envs.VLLM_ILU_FLASH_ATTN_QUANT_TYPE in ("KINT8", "KVINT8")
            ):
                continue
            v_head = getattr(spec, "head_size_v", 0) or 0
            total += spec.num_heads * spec.block_size * v_head * 2 * len(layer_names)
    return total


def _ilu_v2_scale_per_block_total(
    kv_cache_groups: list[KVCacheGroupSpec],
) -> int:
    """Per-block scale bytes that live in the V2 backing buffer.

    Exclude Flash KINT8 and KVINT8 scales allocated outside the KV buffer.
    """
    total = 0
    for group in kv_cache_groups:
        for spec, layer_names in _layers_by_spec(group).items():
            if isinstance(
                spec, (FullAttentionSpec, SlidingWindowSpec)
            ) and envs.VLLM_ILU_FLASH_ATTN_QUANT_TYPE in ("KINT8", "KVINT8"):
                continue
            scale_page = _scale_bytes_for_spec(spec)
            total += scale_page * len(layer_names)
    return total


def _ilu_pool_bytes_per_block(kv_cache_groups: list[KVCacheGroupSpec]) -> int:
    """Scale-aware bytes-per-block used by the community shrink loop.

    available_memory // _ilu_pool_bytes_per_block must equal the num_blocks
    produced by get_kv_cache_config_from_groups so the single re-plan in
    get_kv_cache_configs keeps every rank aligned.
    """
    return (
        origin_get_kv_cache_bytes_per_block(kv_cache_groups)
        + _ilu_v_per_block_total(kv_cache_groups)
        + _ilu_scale_per_block_total(kv_cache_groups)
    )


def get_kv_cache_config_from_groups(
    vllm_config: VllmConfig,
    kv_cache_groups: list[KVCacheGroupSpec],
    available_memory: int,
) -> KVCacheConfig:
    """Plan INT8 KV storage and account for separately allocated buffers."""
    if len(kv_cache_groups) == 0:
        return origin_get_kv_cache_config_from_groups(
            vllm_config, kv_cache_groups, available_memory
        )

    layout = vllm_config.cache_config.get_resolved_kv_cache_layout()
    assert layout.name in ("LBNHC", "LBHNC"), (
        "Only LBNHC or LBHNC layout is supported for int8 quantization"
    )
    kv_bytes_per_block = origin_get_kv_cache_bytes_per_block(kv_cache_groups)
    scale_per_block_total = _ilu_scale_per_block_total(kv_cache_groups)
    v_per_block_total = _ilu_v_per_block_total(kv_cache_groups)

    # K (V2 backing buffer) + V (separate, KINT8) + scale (shared/tail) per
    # block, so num_blocks reflects the real total memory footprint.
    bytes_per_block = kv_bytes_per_block + v_per_block_total + scale_per_block_total
    num_blocks = available_memory // bytes_per_block
    num_blocks = may_override_num_blocks(vllm_config, num_blocks)

    # MLA kernels require contiguous scale views. Reserve a tail outside
    # the KV pages. Flash scales are budgeted but allocated separately.
    v2_scale_per_block_total = _ilu_v2_scale_per_block_total(kv_cache_groups)
    scale_tail = v2_scale_per_block_total * num_blocks
    size = kv_bytes_per_block * num_blocks + scale_tail

    kv_cache_tensors: list[KVCacheTensor] = []
    for group in kv_cache_groups:
        byte_offset = 0
        for spec, layer_names in _layers_by_spec(group).items():
            num_layers = len(layer_names)
            layer_stride, block_stride, _, _, _ = compute_layout_strides(
                spec,
                num_blocks,
                num_layers,
                layout,
            )
            offset = (
                byte_offset
                * max(layer_stride, spec.page_size_bytes)
                // spec.page_size_bytes
            )
            scale_page = _scale_bytes_for_spec(spec)
            is_flash_int8 = isinstance(
                spec, (FullAttentionSpec, SlidingWindowSpec)
            ) and envs.VLLM_ILU_FLASH_ATTN_QUANT_TYPE in ("KINT8", "KVINT8")
            tensor = KVCacheTensor(
                size=size,
                layers=list(layer_names),
                layer_stride=layer_stride,
                block_stride=block_stride,
                offset=offset,
            )
            tensor.is_flash_int8 = is_flash_int8
            tensor.v_head_size = spec.head_size_v if is_flash_int8 else 0
            tensor.scale_size = (
                0 if is_flash_int8 else scale_page * num_layers * num_blocks
            )
            byte_offset += num_layers * spec.page_size_bytes
            kv_cache_tensors.append(tensor)

    logger.info(
        "ilu kv+scale plan: layout=%s kv_bytes_per_block=%s "
        "scale_per_block=%s num_blocks=%s size=%s",
        layout.name,
        kv_bytes_per_block,
        scale_per_block_total,
        num_blocks,
        size,
    )

    return KVCacheConfig(
        num_blocks=num_blocks,
        kv_cache_tensors=kv_cache_tensors,
        kv_cache_groups=kv_cache_groups,
        prefix_cache_retention_interval=(
            vllm_config.cache_config.prefix_cache_retention_interval
        ),
    )


def _groups_layer_key(
    kv_cache_groups: list[KVCacheGroupSpec],
) -> frozenset[str]:
    return frozenset(
        layer_name for group in kv_cache_groups for layer_name in group.layer_names
    )


@dataclass
class _OrderedWorkerSpecs:
    specs: Sequence[dict[str, KVCacheSpec]]
    global_groups: list[KVCacheGroupSpec] | None = None
    _remaining_scratch_by_layers: Counter[frozenset[str]] = field(
        init=False, repr=False
    )

    def __post_init__(self) -> None:
        self._remaining_scratch_by_layers = Counter(
            frozenset(spec) for spec in self.specs
        )

    def resolve(
        self, kv_cache_groups: list[KVCacheGroupSpec]
    ) -> dict[str, KVCacheSpec]:
        """Resolve a worker spec without consuming it.

        vLLM 0.31 may re-plan a worker after finding the global minimum block
        count, so the same projected groups can be planned more than once.
        """
        layer_names = _groups_layer_key(kv_cache_groups)
        matches = [spec for spec in self.specs if set(spec) == layer_names]
        if not matches:
            raise RuntimeError(
                "FP8 wire planning could not match projected KV groups to a "
                "registration-ordered worker spec"
            )
        return matches[0]

    def should_reserve_scratch(self, kv_cache_groups: list[KVCacheGroupSpec]) -> bool:
        """Deduct GPU scratch at most once per worker in ``specs``.

        Outer wrappers (such as PP group narrowing) may pass a fresh transient
        list per call, and community shrink re-invokes ``from_groups`` with
        ``min_blocks * pool_bytes``. Keying by worker layer-set count avoids
        address-reuse collisions and stops a second deduction on shrink.
        """
        return self._remaining_scratch_by_layers[_groups_layer_key(kv_cache_groups)] > 0

    def mark_scratch_reserved(self, kv_cache_groups: list[KVCacheGroupSpec]) -> None:
        key = _groups_layer_key(kv_cache_groups)
        if self._remaining_scratch_by_layers[key] > 0:
            self._remaining_scratch_by_layers[key] -= 1


_ordered_worker_specs: ContextVar[_OrderedWorkerSpecs | None] = ContextVar(
    "ilu_fp8_ordered_worker_specs", default=None
)
_pp_worker_layer_sets: ContextVar[tuple[frozenset[str], ...] | None] = ContextVar(
    "ilu_pp_worker_layer_sets", default=None
)


def _group_layer_spec(group: KVCacheGroupSpec, layer_name: str) -> KVCacheSpec:
    spec = group.kv_cache_spec
    if isinstance(spec, UniformTypeKVCacheSpecs):
        return spec.kv_cache_specs[layer_name]
    return spec


def _is_circular_buffer_group(group: KVCacheGroupSpec) -> bool:
    spec = group.kv_cache_spec
    if isinstance(spec, UniformTypeKVCacheSpecs):
        return bool(spec.kv_cache_specs) and isinstance(
            spec.first_spec, CircularBufferSpec
        )
    return isinstance(spec, CircularBufferSpec)


def _matches_declared_circular_role(
    group: KVCacheGroupSpec, role: str | None
) -> bool:
    if not role or not _is_circular_buffer_group(group):
        return False
    for name in group.layer_names:
        spec = _group_layer_spec(group, name)
        declared = getattr(spec, "kv_cache_grouping_role", None) or getattr(
            spec, "cache_role", None
        )
        if declared != role:
            return False
    return bool(group.layer_names)


def apply_pp_circular_group_policy(
    vllm_config: VllmConfig,
    groups: list[KVCacheGroupSpec],
    worker_layer_sets: tuple[frozenset[str], ...] | None,
) -> list[KVCacheGroupSpec]:
    """Opt-in pre-projection PP split for declared packed-INT8 circular groups.

    Only triggers when ALL four conditions hold:
      1. Selected instance-level INT8 ``KvPlan`` explicitly enables
         ``pp_circular_split_enabled``.
      2. Actual pipeline parallelism is active (``pp_size > 1`` and multiple
         distinct stage layer sets are present).
      3. Resolved KV cache layout is block-outermost (``BLNHC``).
      4. The group is a multi-layer ``CircularBufferSpec`` matching the plan's
         declared ``circular_split_role`` and exceeding a stage's non-circular
         block width anchor.

    Uses ``dataclasses.replace`` so every group metadata field is preserved in
    original order. Non-INT8 (BF16/FP8) and PP=1 runs are never touched.
    """
    from vllm_iluvatar.config.ilu_kv import get_int8_kv_plan

    plan = get_int8_kv_plan(vllm_config)
    if plan is None or not plan.pp_circular_split_enabled:
        return groups

    parallel = getattr(vllm_config, "parallel_config", None)
    pp_size = int(getattr(parallel, "pipeline_parallel_size", 1) or 1)
    if pp_size <= 1 or not groups or not worker_layer_sets or len(worker_layer_sets) <= 1:
        return groups

    cache_cfg = getattr(vllm_config, "cache_config", None)
    resolve_layout = getattr(cache_cfg, "get_resolved_kv_cache_layout", None)
    layout = resolve_layout() if callable(resolve_layout) else None
    if layout is None or layout.name != plan.kv_layout or not layout.is_block_outermost:
        raise ValueError(
            f"{plan.model_id} INT8 PP circular grouping requires {plan.kv_layout}, "
            f"got {getattr(layout, 'name', None)}"
        )

    role = plan.circular_split_role
    if not any(
        len(g.layer_names) > 1 and _matches_declared_circular_role(g, role)
        for g in groups
    ):
        return groups

    stage_anchors: list[int] = []
    for stage_layers in worker_layer_sets:
        anchor = 0
        for group in groups:
            if _is_circular_buffer_group(group):
                continue
            group_bytes = sum(
                _group_layer_spec(group, name).page_size_bytes
                for name in group.layer_names
                if name in stage_layers
            )
            if group_bytes > anchor:
                anchor = group_bytes
        stage_anchors.append(anchor)

    changed = False
    result: list[KVCacheGroupSpec] = []
    for group in groups:
        if not (
            len(group.layer_names) > 1
            and _matches_declared_circular_role(group, role)
        ):
            result.append(group)
            continue
        oversized = any(
            anchor > 0
            and sum(
                _group_layer_spec(group, name).page_size_bytes
                for name in group.layer_names
                if name in stage_layers
            )
            > anchor
            for stage_layers, anchor in zip(worker_layer_sets, stage_anchors)
        )
        if not oversized:
            result.append(group)
            continue
        changed = True
        for name in group.layer_names:
            layer_spec = _group_layer_spec(group, name)
            if isinstance(group.kv_cache_spec, UniformTypeKVCacheSpecs):
                split_spec: KVCacheSpec | None = UniformTypeKVCacheSpecs.from_specs(
                    {name: layer_spec}
                )
                assert split_spec is not None
            else:
                split_spec = layer_spec
            result.append(
                replace(group, layer_names=[name], kv_cache_spec=split_spec)
            )

    if changed:
        logger.info(
            "Split opted-in INT8 CircularBufferSpec groups for PP BLNHC "
            "packing: %d -> %d groups (role=%s, stage_anchors=%s)",
            len(groups),
            len(result),
            role,
            stage_anchors,
        )
    return result


def make_get_kv_cache_groups(
    original: Callable[..., list[KVCacheGroupSpec]],
) -> Callable[..., list[KVCacheGroupSpec]]:
    """Wrap global KV cache grouping with companion-tag protection and PP split."""

    @wraps(original)
    def get_kv_cache_groups(
        vllm_config: VllmConfig,
        kv_cache_spec: dict[str, KVCacheSpec],
    ) -> list[KVCacheGroupSpec]:
        from vllm_iluvatar.v1.core.companion_kv import companion_planes_for_spec

        companion_tags = {
            name: getattr(spec, "cache_dtype_str", None)
            for name, spec in kv_cache_spec.items()
            if companion_planes_for_spec(spec)
        }
        if companion_tags:
            sched_cfg = getattr(vllm_config, "scheduler_config", None)
            if getattr(sched_cfg, "disable_hybrid_kv_cache_manager", False):
                raise ValueError(
                    "Contiguous INT8 companion planes do not support "
                    "--disable-hybrid-kv-cache-manager because unifying "
                    "heterogeneous specs strips companion-plane metadata"
                )
        groups = original(vllm_config, kv_cache_spec)
        if companion_tags:
            for group in groups:
                for name in group.layer_names:
                    expected_tag = companion_tags.get(name)
                    if expected_tag is None:
                        continue
                    grouped_spec = _group_layer_spec(group, name)
                    actual_tag = getattr(grouped_spec, "cache_dtype_str", None)
                    if actual_tag != expected_tag:
                        raise ValueError(
                            f"KV cache grouping stripped companion tag for {name!r}: "
                            f"expected {expected_tag!r}, got {actual_tag!r}"
                        )
        return apply_pp_circular_group_policy(
            vllm_config, groups, _pp_worker_layer_sets.get()
        )

    return get_kv_cache_groups


def make_project_kv_cache_groups_to_worker(
    original: Callable[..., list[KVCacheGroupSpec]],
) -> Callable[..., list[KVCacheGroupSpec]]:
    """Capture pre-projection global groups for PP host-wire planning."""

    @wraps(original)
    def _project_kv_cache_groups_to_worker(
        global_kv_cache_groups: list[KVCacheGroupSpec],
        worker_spec: dict[str, KVCacheSpec],
    ) -> list[KVCacheGroupSpec]:
        planning_context = _ordered_worker_specs.get()
        if planning_context is not None:
            planning_context.global_groups = global_kv_cache_groups
        return original(global_kv_cache_groups, worker_spec)

    return _project_kv_cache_groups_to_worker


def _local_kv_cache_groups(
    kv_cache_groups: list[KVCacheGroupSpec],
) -> list[KVCacheGroupSpec]:
    """Keep empty PP groups for block IDs, but allocate only rank-local layers.

    A projected group can retain a global uniform spec even when this stage
    owns no layers. Remove this adapter after verifying empty PP groups on
    vLLM v0.35.0 or an equivalent backport. There, KVCacheGroup derives
    layer_names from local kv_cache_specs and keeps global metadata in
    unprojected_specs.
    """
    narrowed = []
    for group in kv_cache_groups:
        spec = group.kv_cache_spec
        if not isinstance(spec, UniformTypeKVCacheSpecs):
            narrowed.append(group)
            continue
        owned = {
            name: spec.kv_cache_specs[name]
            for name in group.layer_names
            if name in spec.kv_cache_specs
        }
        if len(owned) == len(spec.kv_cache_specs):
            narrowed.append(group)
            continue
        narrowed.append(
            replace(
                group,
                kv_cache_spec=UniformTypeKVCacheSpecs(
                    block_size=spec.block_size,
                    kv_cache_specs=owned,
                ),
            )
        )
    return narrowed


def make_get_kv_cache_config_from_groups(
    original: Callable[..., KVCacheConfig],
) -> Callable[..., KVCacheConfig]:
    """Plan local PP tensors and wire storage without changing scheduler groups."""

    @wraps(original)
    def get_kv_cache_config_from_groups(
        vllm_config: VllmConfig,
        kv_cache_groups: list[KVCacheGroupSpec],
        available_memory: int,
        kv_cache_spec: dict[str, KVCacheSpec] | None = None,
    ) -> KVCacheConfig:
        config = plan_local(
            vllm_config,
            _local_kv_cache_groups(kv_cache_groups),
            available_memory,
            kv_cache_spec,
        )
        # Restore the original projected groups for scheduler / worker alignment.
        config.kv_cache_groups = kv_cache_groups
        return config

    def plan_local(
        vllm_config: VllmConfig,
        kv_cache_groups: list[KVCacheGroupSpec],
        available_memory: int,
        kv_cache_spec: dict[str, KVCacheSpec] | None,
    ) -> KVCacheConfig:
        pull_wire = use_fp8_ds_mla_wire_staging(vllm_config)
        push_wire = use_host_staging_wire(vllm_config)
        if not pull_wire and not push_wire:
            return original(vllm_config, kv_cache_groups, available_memory)

        planning_context = _ordered_worker_specs.get()
        context_spec = (
            planning_context.resolve(kv_cache_groups)
            if planning_context is not None
            else None
        )
        if kv_cache_spec is None:
            kv_cache_spec = context_spec

        # available_memory==0 is the minimal profiling-cache path. It must not
        # require registration-order metadata or reserve a second allocation.
        plan_wire_staging = bool(kv_cache_groups) and available_memory > 0
        wire_groups: list[KVCacheGroupSpec] | None = None
        if push_wire:
            if plan_wire_staging:
                if kv_cache_spec is None:
                    raise ValueError(
                        "host wire planning needs the registration-ordered "
                        "KV cache spec; get_kv_cache_config_from_groups must be "
                        "reached through the wrapped get_kv_cache_configs"
                    )
                wire_groups = get_push_wire_groups(
                    vllm_config,
                    kv_cache_groups,
                    kv_cache_spec,
                    planning_context.global_groups if planning_context else None,
                )
                scratch_bytes = push_wire_scratch_bytes(
                    vllm_config, kv_cache_groups, wire_groups
                )
                reserve_scratch = (
                    planning_context is None
                    or planning_context.should_reserve_scratch(kv_cache_groups)
                )
                if reserve_scratch:
                    if scratch_bytes > available_memory:
                        raise ValueError(
                            "Host wire scratch does not fit the KV budget: "
                            f"required={scratch_bytes}, available={available_memory}"
                        )
                    logger.info(
                        "Reserving %d bytes of KV budget for host wire scratch "
                        "(compute budget %d -> %d bytes)",
                        scratch_bytes,
                        available_memory,
                        available_memory - scratch_bytes,
                    )
                    available_memory -= scratch_bytes
                    if planning_context is not None:
                        planning_context.mark_scratch_reserved(kv_cache_groups)
                else:
                    logger.debug(
                        "Skipping host wire scratch reservation on community "
                        "shrink re-plan: scratch_bytes=%d, available=%d",
                        scratch_bytes,
                        available_memory,
                    )

            kv_cache_config = original(vllm_config, kv_cache_groups, available_memory)
            kv_cache_config.wire_kv_cache_config = (
                build_push_wire_config(
                    kv_cache_groups, wire_groups, kv_cache_config.num_blocks
                )
                if wire_groups is not None
                else None
            )
            return kv_cache_config

        if plan_wire_staging:
            if kv_cache_spec is None:
                raise ValueError(
                    "FP8 DS MLA wire staging requires the registration-ordered "
                    "KV cache spec; deriving the layer order from the compute "
                    "groups instead silently mislays every SWA page on the "
                    "decode side"
                )
            wire_groups = get_fp8_ds_mla_wire_groups(
                vllm_config, kv_cache_groups, kv_cache_spec
            )
            wire_bytes_per_block = packed_bytes_per_block(
                wire_groups, compute_groups=kv_cache_groups
            )
            original_available_memory = available_memory
            scratch_blocks = get_fp8_wire_scratch_blocks(vllm_config)
            scratch_bytes = (
                FP8_WIRE_SCRATCH_BUFFER_COUNT * scratch_blocks * wire_bytes_per_block
            )
            reserve_scratch = (
                planning_context is None
                or planning_context.should_reserve_scratch(kv_cache_groups)
            )
            if reserve_scratch:
                if scratch_bytes > available_memory:
                    raise ValueError(
                        "FP8 wire GPU scratch does not fit available KV memory: "
                        f"required={scratch_bytes}, available={available_memory}, "
                        f"scratch_buffers={FP8_WIRE_SCRATCH_BUFFER_COUNT}, "
                        f"scratch_blocks={scratch_blocks}"
                    )
                available_memory -= scratch_bytes
                if planning_context is not None:
                    planning_context.mark_scratch_reserved(kv_cache_groups)
                logger.info(
                    "Reserving GPU KV memory for pinned-host FP8 wire staging scratch: "
                    "scratch_buffers=%d, scratch_blocks=%d, "
                    "wire_bytes_per_block=%d, "
                    "scratch_bytes=%d, compute_budget=%d/%d bytes",
                    FP8_WIRE_SCRATCH_BUFFER_COUNT,
                    scratch_blocks,
                    wire_bytes_per_block,
                    scratch_bytes,
                    available_memory,
                    original_available_memory,
                )
            else:
                logger.debug(
                    "Skipping FP8 wire scratch reservation on community shrink "
                    "re-plan: scratch_bytes=%d, available=%d",
                    scratch_bytes,
                    available_memory,
                )
            if vllm_config.cache_config.num_gpu_blocks_override is not None:
                logger.warning(
                    "num_gpu_blocks_override bypasses FP8 wire-staging "
                    "capacity planning; ensure the compute and scratch "
                    "allocations both fit"
                )
        else:
            logger.debug(
                "Skipping FP8 DS MLA wire-staging planning for the minimal "
                "profiling KV cache"
            )

        kv_cache_config = original(vllm_config, kv_cache_groups, available_memory)
        wire_config = (
            build_fp8_ds_mla_wire_config(
                kv_cache_groups,
                wire_groups,
                kv_cache_config.num_blocks,
            )
            if wire_groups is not None
            else None
        )
        # Baseline KVCacheConfig intentionally remains unchanged; worker-only
        # planning state is attached dynamically for the Ilu connector.
        kv_cache_config.wire_kv_cache_config = wire_config
        return kv_cache_config

    return get_kv_cache_config_from_groups


def _resize_wire_config(compute_config: KVCacheConfig) -> None:
    wire_config = getattr(compute_config, "wire_kv_cache_config", None)
    if wire_config is None:
        return

    old_num_blocks = wire_config.num_blocks
    new_num_blocks = compute_config.num_blocks
    if old_num_blocks == new_num_blocks:
        return
    if old_num_blocks <= 0:
        raise ValueError("Cannot resize an FP8 wire cache planned with no blocks")

    wire_config.num_blocks = new_num_blocks
    for tensor in wire_config.kv_cache_tensors:
        assert tensor.size % old_num_blocks == 0
        tensor.size = tensor.size // old_num_blocks * new_num_blocks


KV_CACHE_GROUP_PP_OWNERS_ATTR = "_ilu_kv_cache_group_pp_owners"
KV_CACHE_PP_BYTES_PER_TOKEN_ATTR = "_ilu_kv_cache_pp_bytes_per_token"


def _stage_store_bytes_per_token(cfg: KVCacheConfig) -> float:
    """Compute exact prefix-cacheable KV bytes per token owned by one PP stage."""
    groups = getattr(cfg, "kv_cache_groups", ())
    group_ids = getattr(cfg, "prefix_cacheable_group_ids", None)
    if group_ids is None:
        group_ids = range(len(groups))
    total = 0.0
    for gid in group_ids:
        group = groups[gid]
        if not group.layer_names:
            continue
        spec = group.kv_cache_spec
        if isinstance(spec, UniformTypeKVCacheSpecs):
            # UniformTypeKVCacheSpecs.page_size_bytes sums its member layers;
            # sum only layers owned by this worker in case spec was not narrowed.
            matched = [
                float(getattr(spec.kv_cache_specs[name], "page_size_bytes", 0) or 0)
                for name in group.layer_names
                if name in spec.kv_cache_specs
            ]
            page_bytes = (
                sum(matched)
                if matched
                else float(getattr(spec, "page_size_bytes", 0) or 0)
            )
        else:
            page_bytes = float(getattr(spec, "page_size_bytes", 0) or 0) * len(
                group.layer_names
            )
        block_size = float(max(1, getattr(spec, "block_size", 1) or 1))
        total += (
            page_bytes / block_size if page_bytes > 0 else float(len(group.layer_names))
        )
    return total


def _attach_group_pp_owners(
    vllm_config: Any,
    configs: list[KVCacheConfig],
) -> None:
    """Propagate per-group owning PP stages and per-stage weights onto configs."""
    parallel = getattr(vllm_config, "parallel_config", None)
    pp_size = int(getattr(parallel, "pipeline_parallel_size", 1))
    tp_size = max(1, int(getattr(parallel, "tensor_parallel_size", 1)))
    if pp_size <= 1 or not configs:
        return
    groups = getattr(configs[0], "kv_cache_groups", None)
    if not groups:
        return

    # vLLM orders worker ranks as DP x PP x PCP x TP.
    pcp_size = max(1, int(getattr(parallel, "prefill_context_parallel_size", 1)))
    ranks_per_pp_stage = pcp_size * tp_size
    num_groups = len(groups)
    owners_by_group: list[list[int]] = [[] for _ in range(num_groups)]
    stage_bytes_per_token: list[float] = [0.0] * pp_size
    for worker_idx, cfg in enumerate(configs):
        pp_rank = (worker_idx // ranks_per_pp_stage) % pp_size
        worker_groups = getattr(cfg, "kv_cache_groups", ())
        if len(worker_groups) != num_groups:
            return
        for gid, group in enumerate(worker_groups):
            if group.layer_names and pp_rank not in owners_by_group[gid]:
                owners_by_group[gid].append(pp_rank)
        stage_bytes = _stage_store_bytes_per_token(cfg)
        if stage_bytes > stage_bytes_per_token[pp_rank]:
            stage_bytes_per_token[pp_rank] = stage_bytes

    propagated = tuple(tuple(sorted(stages)) for stages in owners_by_group)
    propagated_weights = tuple(stage_bytes_per_token)
    for cfg in configs:
        setattr(cfg, KV_CACHE_GROUP_PP_OWNERS_ATTR, propagated)
        setattr(cfg, KV_CACHE_PP_BYTES_PER_TOKEN_ATTR, propagated_weights)


def make_get_kv_cache_configs(
    original: Callable[..., list[KVCacheConfig]],
    *,
    plan: Callable[..., list[KVCacheConfig]] | None = None,
    finalize: Callable[[VllmConfig, list[KVCacheConfig]], None] | None = None,
) -> Callable[..., list[KVCacheConfig]]:
    """Run all planning passes in one wire context and finalize after PP ownership."""

    @wraps(original)
    def get_kv_cache_configs(
        vllm_config: VllmConfig,
        kv_cache_specs: list[dict[str, KVCacheSpec]],
        available_memory: list[int],
    ) -> list[KVCacheConfig]:
        from vllm_iluvatar.v1.core.companion_kv import (
            has_companion_planes_in_specs,
            reserve_companion_plane_memory,
        )

        parallel = getattr(vllm_config, "parallel_config", None)
        pp_size = int(getattr(parallel, "pipeline_parallel_size", 1) or 1)
        stage_sets = (
            tuple(
                dict.fromkeys(
                    frozenset(spec)
                    for spec in kv_cache_specs
                    if isinstance(spec, dict)
                )
            )
            if pp_size > 1
            else ()
        )
        pp_token = _pp_worker_layer_sets.set(
            stage_sets if len(stage_sets) > 1 else None
        )
        wire = use_fp8_ds_mla_wire_staging(vllm_config) or use_host_staging_wire(
            vllm_config
        )
        token = (
            _ordered_worker_specs.set(_OrderedWorkerSpecs(kv_cache_specs))
            if wire
            else None
        )
        try:
            def _run_base(cfg, specs, mem):
                if plan is None:
                    return original(cfg, specs, mem)
                return plan(original, cfg, specs, mem)

            if has_companion_planes_in_specs(kv_cache_specs):
                configs = reserve_companion_plane_memory(
                    _run_base, vllm_config, kv_cache_specs, available_memory
                )
            else:
                configs = _run_base(vllm_config, kv_cache_specs, available_memory)
        finally:
            if token is not None:
                _ordered_worker_specs.reset(token)
            _pp_worker_layer_sets.reset(pp_token)

        if wire:
            for config in configs:
                _resize_wire_config(config)
        _attach_group_pp_owners(vllm_config, configs)
        if finalize is not None:
            finalize(vllm_config, configs)
        return configs

    return get_kv_cache_configs


def make_generate_scheduler_kv_cache_config(
    original: Callable[..., KVCacheConfig],
) -> Callable[..., KVCacheConfig]:
    """Remove worker-only wire allocation state from scheduler config."""

    @wraps(original)
    def generate_scheduler_kv_cache_config(
        kv_cache_configs: list[KVCacheConfig],
    ) -> KVCacheConfig:
        cfg = original(kv_cache_configs)
        if any(
            hasattr(worker_config, "wire_kv_cache_config")
            and not getattr(
                getattr(worker_config, "wire_kv_cache_config", None),
                "_keep_on_scheduler",
                False,
            )
            for worker_config in kv_cache_configs
        ):
            cfg.wire_kv_cache_config = None
        return cfg

    return generate_scheduler_kv_cache_config
