# SPDX-License-Identifier: Apache-2.0
"""Generalized contiguous companion-plane KV cache lifecycle.

Models whose INT8 attention requires contiguous side-planes alongside the
primary vLLM KV buffer (e.g., separate contiguous ``V``, per-token ``K_scale``,
and optional per-token ``V_scale`` planes) declare their companion planes via
``register_companion_plane_resolver(cache_dtype_str, resolver)``.

This module handles:
  1. Single-backing-allocation verification and ``O(slots log slots)``
     stride/range non-overlap validation from ``KVCacheConfig`` (identical
     physical primary slots in the single backing buffer share one set of
     companion planes; partial aliases and multi-backing buffers fail fast).
  2. Budget accounting in ``get_kv_cache_configs`` BEFORE ``num_blocks`` is
     finalized, plus pre-mutation budget validation in workers.
  3. Atomic, rollback-safe contiguous ``[num_blocks, ...]`` allocation, layer
     binding, normal V2 ``runner.kv_caches.extend(...)`` registration (native
     V2 COW), mandatory ``kv_block_zeroer`` registration, and exact teardown
     undoing all runner/zeroer/layer mutations.
  4. Strict rejection of unverified ``kv_transfer_config`` connectors and
     ``--disable-hybrid-kv-cache-manager`` spec stripping.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from contextlib import nullcontext
from dataclasses import dataclass
from typing import Any

from vllm_iluvatar.config.ilu_kv import (
    CompanionPlaneSpec,
    ensure_builtin_int8_kv_descriptors,
)

_COMPANION_RESOLVERS: dict[str, Callable[[Any], tuple[CompanionPlaneSpec, ...]]] = {}


def register_companion_plane_resolver(
    cache_dtype_str: str,
    resolver: Callable[[Any], tuple[CompanionPlaneSpec, ...]],
) -> None:
    """Register a pure-Python spec -> companion-plane resolver for a cache tag."""
    if not cache_dtype_str or not isinstance(cache_dtype_str, str):
        raise ValueError("cache_dtype_str must be a non-empty string")
    existing = _COMPANION_RESOLVERS.get(cache_dtype_str)
    if existing is not None and existing is not resolver:
        raise RuntimeError(
            f"Conflicting companion plane resolver for {cache_dtype_str!r}"
        )
    _COMPANION_RESOLVERS[cache_dtype_str] = resolver


def companion_planes_for_spec(spec: Any) -> tuple[CompanionPlaneSpec, ...]:
    """Return companion plane specs for an immutable ``KVCacheSpec``, or ``()``."""
    tag = getattr(spec, "cache_dtype_str", None)
    if not isinstance(tag, str):
        return ()
    resolver = _COMPANION_RESOLVERS.get(tag)
    if resolver is None:
        ensure_builtin_int8_kv_descriptors()
        resolver = _COMPANION_RESOLVERS.get(tag)
    if resolver is None:
        return ()
    return tuple(resolver(spec))


def has_companion_planes_in_specs(
    specs: Sequence[dict[str, Any]],
) -> bool:
    return any(
        bool(companion_planes_for_spec(spec))
        for worker_specs in specs
        if isinstance(worker_specs, dict)
        for spec in worker_specs.values()
    )


def _layer_specs_from_groups(kv_cache_groups: Sequence[Any]) -> dict[str, Any]:
    specs: dict[str, Any] = {}
    for group in kv_cache_groups:
        group_spec = group.kv_cache_spec
        sub_specs = getattr(group_spec, "kv_cache_specs", None)
        if isinstance(sub_specs, dict):
            for name in group.layer_names:
                if name in sub_specs:
                    specs[name] = sub_specs[name]
        else:
            for name in group.layer_names:
                specs[name] = group_spec
    return specs


@dataclass(frozen=True)
class CompanionSlotPlan:
    """One deduplicated physical slot's companion planes."""

    slot_key: tuple[int, int, int]
    planes: tuple[CompanionPlaneSpec, ...]

    @property
    def bytes_per_block(self) -> int:
        return sum(plane.bytes_per_block for plane in self.planes)


@dataclass(frozen=True)
class CompanionPlaneLayout:
    """Alias-deduplicated physical companion-plane plan for one worker."""

    num_blocks: int
    nbytes: int
    slots: tuple[CompanionSlotPlan, ...]
    layer_to_slot: dict[str, int]
    backing_size: int = 0


def _backing_buffer_id(tensor: Any) -> Any:
    """Extract an optional explicit backing-buffer identity marker, if present."""
    for attr in ("shared_by", "backing_id", "buffer_id"):
        val = getattr(tensor, attr, None)
        if val is not None:
            return (attr, val)
    return None


def _equal_stride_slots_overlap(
    off_a: int,
    page_a: int,
    off_b: int,
    page_b: int,
    stride: int,
    num_blocks: int,
) -> bool:
    """Exact O(1) overlap test for two slots sharing ``block_stride == stride``.

    Slot A occupies ``[off_a + a * stride, off_a + a * stride + page_a)`` and
    slot B occupies ``[off_b + b * stride, off_b + b * stride + page_b)`` for
    ``0 <= a, b < num_blocks``. With ``page_a <= stride`` and ``page_b <= stride``,
    setting ``q, r = divmod(off_b - off_a, stride)`` (``0 <= r < stride``),
    overlap holds iff either ``d = -q`` is in ``[-(N-1), N-1]`` with ``r < page_a``
    or ``d = -q - 1`` is in ``[-(N-1), N-1]`` with ``stride - r < page_b``.
    """
    q, r = divmod(off_b - off_a, stride)
    max_delta = num_blocks - 1
    if -max_delta <= -q <= max_delta and r < page_a:
        return True
    return -max_delta <= (-q - 1) <= max_delta and (stride - r) < page_b


def _validate_slots_non_overlapping(
    slots: Sequence[CompanionSlotPlan],
    num_blocks: int,
    backing_size: int,
) -> None:
    """Validate pairwise disjointness of distinct physical slots in O(slots log slots).

    Avoids O(slots * num_blocks) per-block interval materialization while
    remaining exact for both contiguous per-layer (``LBHNC``) and equal-stride
    interleaved (``BLNHC``) single-backing layouts.
    """
    if len(slots) <= 1:
        return

    # Build bounding intervals [start, end) for every distinct slot.
    intervals: list[tuple[int, int, int, int, int]] = []
    for slot in slots:
        off, stride, page = slot.slot_key
        end = off + (num_blocks - 1) * stride + page
        if off < 0 or end > backing_size:
            raise ValueError(
                "Companion-plane primary payload exceeds single backing allocation"
            )
        intervals.append((off, end, stride, page, off))

    # Sweep-line partition into overlapping bounding-envelope clusters.
    # For LBHNC (stride == page), every cluster has size 1 -> O(slots log slots).
    intervals.sort(key=lambda item: (item[0], item[1]))
    clusters: list[list[tuple[int, int, int, int, int]]] = []
    cur_cluster: list[tuple[int, int, int, int, int]] = [intervals[0]]
    cur_max_end = intervals[0][1]
    for item in intervals[1:]:
        if item[0] < cur_max_end:
            cur_cluster.append(item)
            if item[1] > cur_max_end:
                cur_max_end = item[1]
        else:
            clusters.append(cur_cluster)
            cur_cluster = [item]
            cur_max_end = item[1]
    clusters.append(cur_cluster)

    for cluster in clusters:
        if len(cluster) <= 1:
            continue
        if num_blocks == 1:
            # With 1 block, overlapping bounding intervals are direct overlaps.
            raise ValueError(
                "Companion-plane primary payloads have unsupported partial aliases"
            )
        strides = {item[2] for item in cluster}
        if len(strides) != 1:
            raise ValueError(
                "Companion-plane primary payloads have unsupported mixed-stride "
                "partial aliases"
            )
        stride = strides.pop()
        # Sort slots within the equal-stride cluster by residue mod stride.
        by_res = sorted(cluster, key=lambda item: (item[0] % stride, item[0]))
        n = len(by_res)
        for i in range(n):
            off_a, _, _, page_a, _ = by_res[i]
            res_a = off_a % stride
            # Scan forward around Z / stride Z while circular distance < page_a.
            for step in range(1, n):
                j = (i + step) % n
                off_b, _, _, page_b, _ = by_res[j]
                res_b = off_b % stride
                circ_dist = (res_b - res_a) % stride
                if circ_dist >= page_a and res_b != res_a:
                    break
                if _equal_stride_slots_overlap(
                    off_a, page_a, off_b, page_b, stride, num_blocks
                ):
                    raise ValueError(
                        "Companion-plane primary payloads have unsupported partial aliases"
                    )


def plan_companion_planes(kv_cache_config: Any) -> CompanionPlaneLayout:
    """Plan alias-deduplicated contiguous companion planes from ``KVCacheConfig``."""
    specs = _layer_specs_from_groups(kv_cache_config.kv_cache_groups)
    num_blocks = int(kv_cache_config.num_blocks)
    kv_cache_tensors = tuple(kv_cache_config.kv_cache_tensors)

    companion_entries: list[
        tuple[int, Any, int, str, Any, tuple[CompanionPlaneSpec, ...]]
    ] = []
    for t_idx, tensor in enumerate(kv_cache_tensors):
        for index, name in enumerate(tensor.layers):
            spec = specs.get(name)
            if spec is None:
                continue
            planes = companion_planes_for_spec(spec)
            if not planes:
                continue
            companion_entries.append((t_idx, tensor, index, name, spec, planes))

    if not companion_entries:
        return CompanionPlaneLayout(
            num_blocks=num_blocks,
            nbytes=0,
            slots=(),
            layer_to_slot={},
            backing_size=0,
        )

    # Single-backing allocation precondition: every KVCacheTensor in the worker
    # config must slice ONE shared backing allocation of common size.
    if num_blocks <= 0:
        raise ValueError(
            f"Companion-plane KV requires positive num_blocks, got {num_blocks}"
        )
    if getattr(kv_cache_config, "single_backing_buffer", True) is False:
        raise ValueError(
            "Companion-plane KV requires a single shared backing allocation"
        )
    all_sizes = {int(t.size) for t in kv_cache_tensors}
    if len(all_sizes) != 1:
        raise ValueError(
            "Companion-plane KV requires a single shared backing allocation "
            f"across kv_cache_tensors, got distinct sizes {sorted(all_sizes)}"
        )
    backing_size = all_sizes.pop()
    if backing_size <= 0 or backing_size % num_blocks != 0:
        raise ValueError(
            "Companion-plane KV requires a positive single backing allocation "
            f"divisible by num_blocks={num_blocks}, got size={backing_size}"
        )
    backing_ids = {
        bid
        for _, tensor, _, _, _, _ in companion_entries
        if (bid := _backing_buffer_id(tensor)) is not None
    }
    if len(backing_ids) > 1:
        raise ValueError(
            "Companion-plane KV cannot infer aliases across independent "
            f"backing buffers: {sorted(backing_ids, key=str)}"
        )

    alias_index: dict[tuple[int, int, int], int] = {}
    slots: list[CompanionSlotPlan] = []
    layer_to_slot: dict[str, int] = {}
    bytes_per_block_total = 0

    for _t_idx, tensor, index, name, spec, planes in companion_entries:
        page_bytes = int(spec.page_size_bytes)
        offset = int(tensor.offset) + index * int(tensor.layer_stride)
        block_stride = int(tensor.block_stride)
        slot_key = (offset, block_stride, page_bytes)

        if name in layer_to_slot:
            prev_key = slots[layer_to_slot[name]].slot_key
            if prev_key != slot_key:
                raise ValueError(
                    f"{name}: conflicting primary slot placements "
                    f"{prev_key} vs {slot_key}"
                )
            continue

        if slot_key not in alias_index:
            if page_bytes <= 0 or block_stride < page_bytes:
                raise ValueError(
                    f"{name}: invalid primary block geometry for companion planes "
                    f"(num_blocks={num_blocks}, block_stride={block_stride}, "
                    f"page_bytes={page_bytes})"
                )
            last = offset + (num_blocks - 1) * block_stride
            if offset < 0 or last + page_bytes > backing_size:
                raise ValueError(
                    f"{name}: primary payload exceeds single backing allocation "
                    f"(end={last + page_bytes} > size={backing_size})"
                )
            for plane in planes:
                if plane.bytes_per_block % 4 != 0:
                    raise ValueError(
                        f"{name}.{plane.name}: companion plane block bytes "
                        f"({plane.bytes_per_block}) must be 4-byte aligned "
                        "for V2 block zeroing"
                    )
            slot_plan = CompanionSlotPlan(slot_key=slot_key, planes=planes)
            alias_index[slot_key] = len(slots)
            slots.append(slot_plan)
            bytes_per_block_total += slot_plan.bytes_per_block
        else:
            existing_slot = slots[alias_index[slot_key]]
            if existing_slot.planes != planes:
                raise ValueError(
                    f"{name}: layers sharing physical slot {slot_key} "
                    "declared incompatible companion planes"
                )
        layer_to_slot[name] = alias_index[slot_key]

    _validate_slots_non_overlapping(slots, num_blocks, backing_size)

    return CompanionPlaneLayout(
        num_blocks=num_blocks,
        nbytes=bytes_per_block_total * num_blocks,
        slots=tuple(slots),
        layer_to_slot=layer_to_slot,
        backing_size=backing_size,
    )


def validate_companion_plane_budget(
    kv_cache_config: Any,
    layout: CompanionPlaneLayout,
    available_memory: int | None,
    *,
    extra_bytes: int = 0,
    num_gpu_blocks_override: int | None = None,
) -> None:
    """Validate primary + companion + extra bytes against worker budget BEFORE mutation."""
    if (
        not layout.nbytes
        or num_gpu_blocks_override is not None
        or available_memory is None
    ):
        return
    sizes = {int(t.size) for t in kv_cache_config.kv_cache_tensors}
    if len(sizes) != 1:
        raise ValueError(
            "Companion INT8 KV cache requires a single common primary backing size"
        )
    payload_bytes = sizes.pop()
    required = payload_bytes + layout.nbytes + extra_bytes
    if required > available_memory:
        raise ValueError(
            "Companion INT8 KV cache exceeds its profiled budget: "
            f"payload={payload_bytes}, companion={layout.nbytes}, "
            f"extra={extra_bytes}, required={required}, available={available_memory}"
        )


def reserve_companion_plane_memory(
    original: Callable[..., list[Any]],
    vllm_config: Any,
    specs: list[dict[str, Any]],
    available_memory: list[int],
) -> list[Any]:
    """Account for companion-plane bytes BEFORE ``num_blocks`` is finalized.

    Mirrors ``deepseek_v41.indexer_kv.reserve_indexer_scale_memory``: pass 1
    inspects actual physical aliasing from the planner without allocating GPU
    memory; pass 2 replans with the primary-payload share of the budget so
    ``primary + companion <= available_memory`` across all ranks.
    """
    if not has_companion_planes_in_specs(specs):
        return original(vllm_config, specs, available_memory)

    if getattr(vllm_config, "kv_transfer_config", None) is not None:
        raise ValueError(
            "Contiguous INT8 companion planes do not support unverified "
            "kv_transfer_config / KV connectors"
        )
    sched_cfg = getattr(vllm_config, "scheduler_config", None)
    if getattr(sched_cfg, "disable_hybrid_kv_cache_manager", False):
        raise ValueError(
            "Contiguous INT8 companion planes do not support "
            "--disable-hybrid-kv-cache-manager because unifying heterogeneous "
            "specs strips companion-plane metadata"
        )

    planned = original(vllm_config, specs, available_memory)
    cache_cfg = getattr(vllm_config, "cache_config", None)
    if getattr(cache_cfg, "num_gpu_blocks_override", None) is not None:
        return planned

    reserved: list[int] = []
    any_adjusted = False
    for config, budget in zip(planned, available_memory, strict=True):
        layout = plan_companion_planes(config)
        if not layout.nbytes or budget <= 0:
            reserved.append(budget)
            continue
        payload = layout.backing_size
        if config.num_blocks <= 0 or payload % config.num_blocks:
            raise ValueError(
                "Companion-plane allocation must have integral per-block payload bytes"
            )
        payload_per_block = payload // config.num_blocks
        companion_per_block = layout.nbytes // config.num_blocks
        blocks = budget // (payload_per_block + companion_per_block)
        reserved.append(blocks * payload_per_block)
        any_adjusted = True

    if not any_adjusted:
        return planned
    return original(vllm_config, specs, reserved)


def _resolve_torch_dtype(dtype_name: str):
    import torch

    mapping = {
        "int8": torch.int8,
        "uint8": torch.uint8,
        "float8_e4m3fn": torch.float8_e4m3fn,
        "float16": torch.float16,
        "bfloat16": torch.bfloat16,
        "int16": torch.int16,
        "float32": torch.float32,
        "int32": torch.int32,
    }
    return mapping[dtype_name]


def _remove_ptrs_from_zeroer_meta(zeroer: Any, owned_ptrs: set[int]) -> None:
    """Filter ``owned_ptrs`` out of a live ``kv_block_zeroer._meta`` table."""
    meta = getattr(zeroer, "_meta", None)
    if meta is None or not owned_ptrs:
        return
    if not isinstance(meta, tuple) or len(meta) < 3:
        zeroer._meta = None
        return
    old_addresses, old_strides, old_sizes, *_ = meta
    if not hasattr(old_addresses, "cpu"):
        zeroer._meta = None
        return
    addrs = old_addresses.cpu().tolist()
    strides = old_strides.cpu().tolist()
    sizes = old_sizes.cpu().tolist()
    kept = [
        (a, st, sz)
        for a, st, sz in zip(addrs, strides, sizes)
        if int(a) not in owned_ptrs
    ]
    if not kept:
        zeroer._meta = None
        return
    import torch

    k_addrs, k_strides, k_sizes = zip(*kept)
    count = len(kept)
    metadata = torch.empty(count * 24, dtype=torch.uint8, device=zeroer.device)
    addr = metadata[: count * 8].view(torch.uint64)
    stride = metadata[count * 8 : count * 16].view(torch.int64)
    size = metadata[count * 16 :].view(torch.int64)
    for tensor, values in ((addr, k_addrs), (stride, k_strides), (size, k_sizes)):
        tensor.copy_(torch.tensor(values, dtype=tensor.dtype, device="cpu"))
    block_size = min(1 << (max(k_sizes) - 1).bit_length(), 1024)
    zeroer._meta = (
        addr,
        stride,
        size,
        (max(k_sizes) + block_size - 1) // block_size,
        block_size,
        count,
    )


_UNSET = object()


class CompanionKVState:
    """Worker-owned contiguous ``[num_blocks, ...]`` companion planes.

    Planes have stable addresses across CUDA Graph capture/replay, share
    storage across physically aliased primary slots, register into normal V2
    ``runner.kv_caches`` for native COW, and register into ``kv_block_zeroer``.
    Registration and teardown are atomic and rollback-safe.
    """

    def __init__(
        self,
        layout: CompanionPlaneLayout,
        device: Any,
        forward_context: dict[str, Any],
    ) -> None:
        import torch

        self.layout = layout
        self.context = dict(forward_context)
        self._slot_planes: list[dict[str, Any]] = []
        self.layer_planes: dict[str, dict[str, Any]] = {}
        self._registered_runner: Any = None
        self._registered_planes: tuple[Any, ...] = ()
        self._registered_zeroer: Any = None
        self._prev_zeroer_meta: Any = None
        self._post_zeroer_meta: Any = _UNSET
        self._registered_ptrs: set[int] = set()

        # Pre-validate ALL target layers before allocating any memory.
        for name in layout.layer_to_slot:
            if name not in self.context:
                raise KeyError(
                    f"{name}: companion KV layer missing from static_forward_context"
                )
            layer = self.context[name]
            if getattr(layer, "ilu_kv_companion_planes", None) is not None:
                raise ValueError(
                    f"{name}: companion KV planes are already bound on this layer"
                )

        try:
            for slot in layout.slots:
                planes: dict[str, Any] = {}
                for spec in slot.planes:
                    tensor = torch.zeros(
                        (layout.num_blocks, *spec.shape_per_block),
                        dtype=_resolve_torch_dtype(spec.dtype_name),
                        device=device,
                    )
                    planes[spec.name] = tensor
                self._slot_planes.append(planes)

            for name, slot_idx in layout.layer_to_slot.items():
                planes = self._slot_planes[slot_idx]
                layer = self.context[name]
                binder = getattr(layer, "bind_companion_kv_caches", None)
                layer._ilu_companion_kv_owner = self
                self.layer_planes[name] = planes
                if callable(binder):
                    binder(planes)
                else:
                    layer.ilu_kv_companion_planes = planes
        except BaseException:
            self.release()
            raise

    def all_planes(self) -> tuple[Any, ...]:
        """Return all unique contiguous ``[num_blocks, ...]`` plane tensors."""
        result: list[Any] = []
        for slot_dict in self._slot_planes:
            result.extend(slot_dict.values())
        return tuple(result)

    def register_with_runner(
        self,
        model_runner: Any,
        *,
        extend_zeroer_fn: Callable[..., None] | None = None,
        require_zeroer: bool = True,
    ) -> None:
        """Atomically attach planes to V2 ``runner.kv_caches`` (COW) & zeroer.

        Validates preconditions before mutating ``runner.kv_caches``; rolls back
        both ``runner.kv_caches`` and ``kv_block_zeroer._meta`` if any step fails.
        """
        if self._registered_runner is not None:
            raise RuntimeError("CompanionKVState is already registered with a runner")
        planes = self.all_planes()
        if not planes:
            return
        kv_caches = getattr(model_runner, "kv_caches", None)
        if not isinstance(kv_caches, list):
            raise RuntimeError(
                "Companion KV planes require a mutable model_runner.kv_caches list"
            )

        # Ensure zeroer availability BEFORE mutating runner.kv_caches.
        zeroer = getattr(model_runner, "kv_block_zeroer", None)
        if zeroer is None:
            init_zero = getattr(model_runner, "_init_kv_zero_meta", None)
            if callable(init_zero):
                init_zero()
            zeroer = getattr(model_runner, "kv_block_zeroer", None)
        if require_zeroer and zeroer is None:
            raise RuntimeError(
                "Companion KV planes require model_runner.kv_block_zeroer for "
                "physical block zeroing; refusing partial registration"
            )

        prev_meta = getattr(zeroer, "_meta", None) if zeroer is not None else None
        try:
            kv_caches.extend(planes)
            self._registered_runner = model_runner
            self._registered_planes = planes

            if zeroer is not None:
                if extend_zeroer_fn is None:
                    from vllm_iluvatar.models.deepseek_v41.indexer_kv import (
                        extend_kv_zeroer,
                    )

                    extend_zeroer_fn = extend_kv_zeroer
                self._registered_zeroer = zeroer
                self._prev_zeroer_meta = prev_meta
                self._registered_ptrs = {
                    int(p.data_ptr()) for p in planes if hasattr(p, "data_ptr")
                }
                extend_zeroer_fn(zeroer, self.layout.num_blocks, planes)
                self._post_zeroer_meta = getattr(zeroer, "_meta", None)
        except BaseException:
            self.unregister_from_runner()
            raise

    def unregister_from_runner(self) -> None:
        """Undo ``runner.kv_caches`` and ``kv_block_zeroer`` registrations exactly."""
        if self._registered_zeroer is not None:
            zeroer = self._registered_zeroer
            current_meta = getattr(zeroer, "_meta", None)
            if (
                self._post_zeroer_meta is _UNSET
                or current_meta is self._post_zeroer_meta
            ):
                zeroer._meta = self._prev_zeroer_meta
            else:
                _remove_ptrs_from_zeroer_meta(zeroer, self._registered_ptrs)
            self._registered_zeroer = None
            self._prev_zeroer_meta = None
            self._post_zeroer_meta = _UNSET
            self._registered_ptrs = set()

        if self._registered_runner is not None:
            kv_caches = getattr(self._registered_runner, "kv_caches", None)
            if isinstance(kv_caches, list) and self._registered_planes:
                owned_ids = {id(plane) for plane in self._registered_planes}
                kv_caches[:] = [
                    tensor for tensor in kv_caches if id(tensor) not in owned_ids
                ]
            self._registered_runner = None
            self._registered_planes = ()

    def release(self) -> None:
        """Atomically undo runner/zeroer registrations and clear layer bindings."""
        self.unregister_from_runner()
        for name in list(self.layer_planes):
            layer = self.context.get(name)
            if (
                layer is not None
                and getattr(layer, "_ilu_companion_kv_owner", None) is self
            ):
                clearer = getattr(layer, "clear_companion_kv_caches", None)
                if callable(clearer):
                    clearer()
                else:
                    layer.ilu_kv_companion_planes = None
                layer._ilu_companion_kv_owner = None
        self.layer_planes.clear()
        self._slot_planes.clear()
        self.context.clear()


def _primary_kv_rollback(
    runner: Any, forward_context: dict[str, Any]
) -> Callable[[], None]:
    # The V2 initializer replaces runner metadata and layer KV views, and
    # indexer registration can also extend the previous lists in place.
    owners = (
        runner,
        getattr(runner, "speculator", None),
        getattr(runner, "compilation_config", None),
    )
    owner_state = [
        (owner, vars(owner).copy()) for owner in owners if hasattr(owner, "__dict__")
    ]
    cache_lists = [
        (value, value.copy())
        for key in ("kv_caches", "kv_scale_caches")
        if isinstance(value := getattr(runner, key, None), list)
    ]
    zeroer = getattr(runner, "kv_block_zeroer", None)
    zeroer_meta = getattr(zeroer, "_meta", _UNSET)
    bindings = [
        (layer, name, getattr(layer, name, _UNSET))
        for layer in forward_context.values()
        for name in ("kv_cache", "kv_cache_scale", "kv_scale_cache")
    ]
    bindings.extend(
        (impl, name, getattr(impl, name, _UNSET))
        for layer in forward_context.values()
        if (impl := getattr(layer, "impl", None)) is not None
        for name in ("_k_scale_cache", "_v_scale_cache")
    )

    def restore() -> None:
        for cache_list, original in cache_lists:
            cache_list[:] = original
        for owner, attributes in owner_state:
            current = vars(owner)
            for name in current.keys() - attributes.keys():
                del current[name]
            current.update(attributes)
        if zeroer is not None:
            if zeroer_meta is _UNSET:
                if hasattr(zeroer, "_meta"):
                    del zeroer._meta
            else:
                zeroer._meta = zeroer_meta
        for layer, name, value in bindings:
            if value is _UNSET:
                if hasattr(layer, name):
                    delattr(layer, name)
            else:
                setattr(layer, name, value)

    return restore


def initialize_companion_kv_atomic(
    kv_cache_config: Any,
    *,
    vllm_config: Any,
    model_runner: Any,
    device: Any,
    forward_context: dict[str, Any],
    init_primary: Callable[[], Any],
    finalize: Callable[[], None] | None = None,
    available_memory: int | None = None,
    extra_bytes: int = 0,
    pool_context: Callable[[], Any] | None = None,
    extend_zeroer_fn: Callable[..., None] | None = None,
    require_zeroer: bool = True,
) -> tuple[CompanionKVState | None, Any]:
    """Validate, allocate, bind, initialize primary KV, and register atomically.

    Shared by both formal worker initialization and V2 profiling. Budget and
    contract checks run BEFORE any allocation or runner mutation; any failure
    rolls back layer bindings, ``runner.kv_caches``, and ``kv_block_zeroer``.
    """
    layout = plan_companion_planes(kv_cache_config)
    if not layout.layer_to_slot:
        result = init_primary()
        if finalize is not None:
            finalize()
        return None, result

    if not getattr(vllm_config, "use_v2_model_runner", False):
        raise NotImplementedError(
            "Contiguous INT8 companion-plane KV cache requires model runner V2"
        )
    if getattr(vllm_config, "kv_transfer_config", None) is not None:
        raise ValueError(
            "Contiguous INT8 companion planes do not support unverified "
            "kv_transfer_config / KV connectors"
        )
    sched_cfg = getattr(vllm_config, "scheduler_config", None)
    if getattr(sched_cfg, "disable_hybrid_kv_cache_manager", False):
        raise ValueError(
            "Contiguous INT8 companion planes do not support "
            "--disable-hybrid-kv-cache-manager"
        )

    cache_cfg = getattr(vllm_config, "cache_config", None)
    validate_companion_plane_budget(
        kv_cache_config,
        layout,
        available_memory,
        extra_bytes=extra_bytes,
        num_gpu_blocks_override=getattr(cache_cfg, "num_gpu_blocks_override", None),
    )

    ctx_mgr = pool_context() if callable(pool_context) else nullcontext()
    rollback_primary = _primary_kv_rollback(model_runner, forward_context)
    state = None
    try:
        with ctx_mgr:
            state = CompanionKVState(layout, device, forward_context)
        result = init_primary()
        state.register_with_runner(
            model_runner,
            extend_zeroer_fn=extend_zeroer_fn,
            require_zeroer=require_zeroer,
        )
        if finalize is not None:
            finalize()
    except BaseException:
        try:
            if state is not None:
                state.release()
        finally:
            rollback_primary()
        raise
    return state, result
