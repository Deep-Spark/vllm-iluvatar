"""Allocation and lifetime support for signed grouped main-attention KV.

The scheduler owns physical block IDs.  The scale plane follows the payload
allocation's layer placement and uses those same IDs; it has no block table.
"""

from __future__ import annotations

import operator
import threading
from contextlib import contextmanager
from dataclasses import dataclass
from typing import Any

import torch

from vllm_iluvatar import envs
from vllm_iluvatar.models.deepseek_v41.compressed_kv_restore import RestorePlanTracker
from vllm_iluvatar.v1.worker.gpu.compressed_kv_policy import (
    CompressedKVPolicy,
    has_model_identity,
    register_compressed_kv_policy,
    resolve_compressed_kv_format,
    resolve_compressed_kv_policy,
    resolve_raw_compressed_kv_format_name,
    uses_compact_compressed_kv_for_config,
)
from vllm_iluvatar.v1.worker.gpu.compressed_kv_policy import (
    raw_generic_compressed_kv_format_name as raw_generic_compressed_kv_format_name,
)

PAYLOAD_PAGE_BYTES = 65536
WORKSPACE_BYTES = 128 * 1024 * 1024
PREFILL_WORKSPACE_BYTES = 512 * 1024 * 1024
ENCODING_VERSION = 1


def uses_compact_compressed_kv(vllm_config) -> bool:
    """True when the matched model policy selects compact per-layer scale planes."""
    return uses_compact_compressed_kv_for_config(vllm_config)


def prefill_producer_for_config(vllm_config) -> bool:
    """Identify the producer role without inferring it from an arena size."""
    transfer = getattr(vllm_config, "kv_transfer_config", None)
    return getattr(transfer, "kv_role", None) in ("kv_producer", "kv_both")


def workspace_bytes_for_config(vllm_config) -> int:
    """Reserve one arena by PD role (512 MiB on prefill producer, 128 MiB on decode).

    For GLM-5.3-Flash, prefill producers use the 512 MiB arena for active-block
    BF16 dequantization feeding ``flash_mla_sparse_fwd(..., kpool=4)`` while
    decode workers keep the compact 128 MiB arena for fused on-the-fly MLA.
    """
    return (
        PREFILL_WORKSPACE_BYTES
        if prefill_producer_for_config(vllm_config)
        else WORKSPACE_BYTES
    )


def _dsv41_retained_mapper_bytes(vllm_config) -> int:
    """Credit one retained int32 CI/length pair for DeepSeek-V4.1 restore mappers."""
    model_config = vllm_config.model_config
    text_config = getattr(model_config, "hf_text_config", None)
    if text_config is None:
        text_config = model_config.hf_config
    values = (
        vllm_config.scheduler_config.max_num_batched_tokens,
        text_config.index_topk,
    )
    sizes = []
    for value in values:
        try:
            size = operator.index(value)
        except TypeError as error:
            raise ValueError(
                "Compressed mapper bounds must be positive integers"
            ) from error
        if isinstance(value, bool) or size <= 0:
            raise ValueError("Compressed mapper bounds must be positive integers")
        sizes.append(size)
    tokens, topk = sizes
    return sum(((size * 4 + 511) // 512) * 512 for size in (tokens * topk, tokens))


def retained_mapper_bytes_for_config(vllm_config) -> int:
    """Credit one retained int32 CI/length pair inside the worker total.

    Delegates to the matched model's compressed-KV policy when available;
    falls back to DeepSeek-V4.1 mapper accounting for bare configs lacking
    model metadata.
    """
    policy = resolve_compressed_kv_policy(vllm_config)
    if policy is not None and policy.retained_mapper_bytes is not None:
        return policy.retained_mapper_bytes(vllm_config)
    return _dsv41_retained_mapper_bytes(vllm_config)


def _workspace_bytes(value: int) -> int:
    try:
        value = operator.index(value)
    except TypeError as error:
        raise ValueError(
            "Compressed KV workspace bytes must be a positive integer"
        ) from error
    if value <= 0:
        raise ValueError("Compressed KV workspace bytes must be a positive integer")
    return value


def _dsv41_raw_format_name(_vllm_config: Any = None) -> str:
    """DeepSeek-V4.1 format priority: explicit generic env > legacy DS41 env."""
    generic = (
        str(getattr(envs, "VLLM_ILU_COMPRESSED_KV_FORMAT", "") or "").strip().lower()
    )
    if generic:
        return generic
    legacy = (
        str(getattr(envs, "VLLM_ILU_DS41_COMPRESSED_KV_FORMAT", "none") or "")
        .strip()
        .lower()
    )
    return legacy or "none"


def _validate_dsv41_compressed_kv_worker(vllm_config: Any) -> None:
    if vllm_config.cache_config.cache_dtype != "bfloat16":
        raise ValueError(
            "DS41 compressed main KV requires --kv-cache-dtype bfloat16 for SWA"
        )


def raw_main_kv_format_name(vllm_config: Any = None) -> str:
    """Resolve raw format string via the matched model policy (or DS41 fallback)."""
    if vllm_config is not None and (
        resolve_compressed_kv_policy(vllm_config) is not None
        or has_model_identity(vllm_config)
    ):
        return resolve_raw_compressed_kv_format_name(vllm_config)
    return _dsv41_raw_format_name(None)


def main_kv_format():
    """Resolve the opt-in DS41 format without changing the global SWA/KDA cache dtype."""
    value = _dsv41_raw_format_name(None)
    if value == "none":
        return None
    from ixformer.inference.functions.models.deepseek_v41.kv.common.quantized_kv_format import (
        resolve_quant_format,
    )

    return resolve_quant_format(value)


def main_kv_format_for_config(vllm_config: Any = None):
    """Resolve the opt-in compressed KV format scoped to ``vllm_config``."""
    if vllm_config is None or (
        resolve_compressed_kv_policy(vllm_config) is None
        and not has_model_identity(vllm_config)
    ):
        return main_kv_format()
    return resolve_compressed_kv_format(vllm_config)


def main_kv_format_factors(fmt: Any) -> dict[str, Any]:
    """Return compatibility-hash factors for a resolved compressed main-KV format."""
    if fmt is None:
        return {}
    return {
        "compressed_kv_encoding": ENCODING_VERSION,
        "compressed_kv_format": fmt.name,
        "compressed_kv_group_size": fmt.group_size,
        "compressed_kv_scale_dtype": "float16",
        "compressed_kv_layout": "page_row_payload+page_row_group",
        "compressed_kv_page_bytes": PAYLOAD_PAGE_BYTES,
    }


def format_factors(vllm_config: Any = None) -> dict[str, Any]:
    from vllm_iluvatar.models.deepseek_v41.indexer_kv import indexer_format_factors
    from vllm_iluvatar.models.glm_moe_dsa.kv_compatibility import (
        glm_dsa_int8_compat_factors,
    )

    factors = dict(indexer_format_factors())
    factors.update(glm_dsa_int8_compat_factors())
    fmt = main_kv_format_for_config(vllm_config)
    factors.update(main_kv_format_factors(fmt))
    return factors


def is_quantized_main_spec(spec: Any) -> bool:
    return getattr(spec, "cache_dtype_str", None) in ("i8g64", "i4g32")


def layer_specs(groups) -> dict[str, Any]:
    result = {}
    for group in groups:
        per_layer = getattr(group.kv_cache_spec, "kv_cache_specs", None)
        for name in group.layer_names:
            result[name] = per_layer[name] if per_layer else group.kv_cache_spec
    return result


def cache_group_geometry(group) -> dict[str, Any]:
    """Receipt geometry with codec identity for every owning main layer."""
    geometry = {
        "block_size": group.kv_cache_spec.block_size,
        "layer_names": list(group.layer_names),
        "dtype": str(group.kv_cache_spec.dtype),
    }
    formats = {
        name: spec.cache_dtype_str
        for name, spec in layer_specs([group]).items()
        if is_quantized_main_spec(spec)
    }
    if formats:
        geometry["compressed_main_kv"] = {
            "formats": formats,
            "encoding_version": ENCODING_VERSION,
            "scale_dtype": "float16",
            "layout": "page_row_payload+page_row_group",
        }
    return geometry


@dataclass(frozen=True)
class CacheBudget:
    total_bytes: int
    payload_bytes: int
    scale_page_bytes: int
    workspace_bytes: int = WORKSPACE_BYTES
    retained_mapper_bytes: int = 0
    prefill_producer: bool = False

    @property
    def arena_bytes(self) -> int:
        return self.workspace_bytes - self.retained_mapper_bytes

    @classmethod
    def create(
        cls,
        available_bytes: int,
        fmt,
        head_dim: int = 512,
        *,
        workspace_bytes: int = WORKSPACE_BYTES,
        retained_mapper_bytes: int = 0,
        prefill_producer: bool = False,
    ):
        from ixformer.inference.functions.models.deepseek_v41.kv.common.quantized_kv_format import (
            payload_budget_bytes,
        )

        workspace_bytes = _workspace_bytes(workspace_bytes)
        if not isinstance(prefill_producer, bool):
            raise ValueError("Compressed KV producer role must be a boolean")
        try:
            credit = operator.index(retained_mapper_bytes)
        except TypeError as error:
            raise ValueError(
                "Compressed mapper credit must be a nonnegative integer"
            ) from error
        if isinstance(retained_mapper_bytes, bool) or credit < 0:
            raise ValueError("Compressed mapper credit must be a nonnegative integer")
        if credit >= workspace_bytes:
            raise ValueError(
                "Compressed mapper credit leaves no usable workspace arena"
            )
        scale_page_bytes = fmt.scale_page_bytes(head_dim)
        payload_bytes = payload_budget_bytes(
            available_bytes,
            payload_block_bytes=PAYLOAD_PAGE_BYTES,
            scale_block_bytes=scale_page_bytes,
            fixed_overhead_bytes=workspace_bytes,
        )
        if payload_bytes == 0:
            raise ValueError("Compressed KV budget cannot fit workspace and one page")
        return cls(
            available_bytes,
            payload_bytes,
            scale_page_bytes,
            workspace_bytes,
            credit,
            prefill_producer,
        )

    @classmethod
    def create_compact(
        cls,
        available_bytes: int,
        fmt,
        head_dim: int = 512,
        *,
        workspace_bytes: int = WORKSPACE_BYTES,
        retained_mapper_bytes: int = 0,
        prefill_producer: bool = False,
    ):
        """Deduct only fixed workspace; exact compact scales are reserved in planner."""
        workspace_bytes = _workspace_bytes(workspace_bytes)
        if not isinstance(prefill_producer, bool):
            raise ValueError("Compressed KV producer role must be a boolean")
        try:
            credit = operator.index(retained_mapper_bytes)
        except TypeError as error:
            raise ValueError(
                "Compressed mapper credit must be a nonnegative integer"
            ) from error
        if isinstance(retained_mapper_bytes, bool) or credit < 0:
            raise ValueError("Compressed mapper credit must be a nonnegative integer")
        if credit >= workspace_bytes:
            raise ValueError(
                "Compressed mapper credit leaves no usable workspace arena"
            )
        scale_page_bytes = fmt.scale_page_bytes(head_dim)
        remaining = available_bytes - workspace_bytes
        if remaining < PAYLOAD_PAGE_BYTES + scale_page_bytes:
            raise ValueError("Compressed KV budget cannot fit workspace and one page")
        return cls(
            available_bytes,
            remaining,
            scale_page_bytes,
            workspace_bytes,
            credit,
            prefill_producer,
        )

    def validate(self, payload_bytes: int, scale_bytes: int) -> None:
        required = payload_bytes + scale_bytes + self.workspace_bytes
        if required > self.total_bytes:
            raise ValueError(
                "Compressed KV allocation exceeds its profiled budget: "
                f"payload={payload_bytes}, scales={scale_bytes}, "
                f"workspace={self.workspace_bytes}, required={required}, "
                f"available={self.total_bytes}. Check num_gpu_blocks_override "
                "and kv_cache_memory_bytes."
            )


@dataclass(frozen=True)
class ScalePlacement:
    offset_elements: int
    block_stride_elements: int
    rows: int
    groups: int
    blocks_per_page: int = 1


@dataclass(frozen=True)
class ScaleLayout:
    payload_bytes: int
    scale_bytes: int
    num_blocks: int
    placements: dict[str, ScalePlacement]


def _has_hybrid_state_specs(specs: dict[str, Any]) -> bool:
    """Return True when the KV plan mixes non-MLA hybrid states (e.g. Mamba/KDA)."""
    try:
        from vllm.v1.kv_cache_interface import KpoolTailSpec, MambaSpec

        hybrid_types = (MambaSpec, KpoolTailSpec)
    except ImportError:
        try:
            from vllm.v1.kv_cache_interface import MambaSpec

            hybrid_types = (MambaSpec,)
        except ImportError:
            return False
    return any(isinstance(spec, hybrid_types) for spec in specs.values())


def _payload_pool_bytes(config) -> int:
    tensors = getattr(config, "kv_cache_tensors", ()) or ()
    if not tensors:
        raise ValueError("Compressed KV requires at least one payload allocation")
    if any(getattr(tensor, "block_stride", 0) > 0 for tensor in tensors):
        sizes = {tensor.size for tensor in tensors}
        if len(sizes) != 1:
            raise ValueError("Compressed KV requires one shared payload allocation")
        return sizes.pop()
    return sum(tensor.size for tensor in tensors)


def plan_compact_scale_layout(config, fmt, head_dim: int = 512) -> ScaleLayout:
    """Allocate compact dense FP16 scales only for quantized main MLA layers.

    Unlike DSv4.1's pool-mirroring layout, hybrid models such as GLM-5.3-Flash
    share the payload pool with Mamba/KDA and indexer caches whose pages are
    neither 64 KiB aligned nor scale-bearing. Only unique physical quantized
    MLA slices receive scale storage; aliased layers share the same slice.
    """
    if config.num_blocks <= 0:
        raise ValueError("Compressed KV needs a positive physical block count")
    payload_bytes = _payload_pool_bytes(config)
    specs = layer_specs(config.kv_cache_groups)
    rows = fmt.rows_per_page(head_dim)
    groups = fmt.scale_groups(head_dim)
    scale_page_elements = rows * groups

    aliases: dict[tuple[int, int, int, int], ScalePlacement] = {}
    placements: dict[str, ScalePlacement] = {}
    elements = 0
    dense_intervals_by_pool: dict[int, list[tuple[int, int]]] = {}
    strided_intervals_by_pool: dict[int, list[tuple[int, int]]] = {}

    for t_idx, tensor in enumerate(config.kv_cache_tensors):
        members = getattr(tensor, "layers", None)
        if members is None:
            members = getattr(tensor, "shared_by", ())
        layer_stride = getattr(tensor, "layer_stride", 0) or 0
        tensor_block_stride = getattr(tensor, "block_stride", 0) or 0
        tensor_offset = getattr(tensor, "offset", 0) or 0
        pool_key = 0 if tensor_block_stride > 0 else t_idx + 1
        for index, name in enumerate(members):
            spec = specs.get(name)
            if spec is None or not is_quantized_main_spec(spec):
                continue
            blocks_per_page = spec.page_size_bytes // PAYLOAD_PAGE_BYTES
            storage_block = getattr(spec, "storage_block_size", None)
            kernel_rows = (
                spec.get_num_kernel_states(storage_block)
                if storage_block is not None
                else spec.num_states
            )
            if (
                spec.cache_dtype_str != fmt.name
                or spec.dtype is not torch.uint8
                or spec.state_content_size_bytes != fmt.payload_bytes(head_dim)
                or blocks_per_page < 1
                or spec.page_size_bytes % PAYLOAD_PAGE_BYTES
                or spec.num_states != rows * blocks_per_page
                or kernel_rows != rows
            ):
                raise ValueError(
                    f"{name}: incompatible compressed KV page geometry: {spec}"
                )
            offset = tensor_offset + index * layer_stride
            block_stride = tensor_block_stride or spec.page_size_bytes
            if block_stride < spec.page_size_bytes:
                raise ValueError(f"{name}: overlapping compressed KV manager pages")
            if blocks_per_page > 1 and block_stride != spec.page_size_bytes:
                raise ValueError(
                    f"{name}: compressed manager pages must be dense "
                    "for kernel block splitting"
                )
            last = offset + (config.num_blocks - 1) * block_stride
            if offset < 0 or last + spec.page_size_bytes > tensor.size:
                raise ValueError(f"{name}: compressed payload exceeds its allocation")
            alias_key = (pool_key, offset, block_stride, spec.page_size_bytes)
            if alias_key not in aliases:
                placement = ScalePlacement(
                    offset_elements=elements,
                    block_stride_elements=scale_page_elements,
                    rows=rows,
                    groups=groups,
                    blocks_per_page=blocks_per_page,
                )
                aliases[alias_key] = placement
                elements += config.num_blocks * blocks_per_page * scale_page_elements
                if block_stride == spec.page_size_bytes:
                    dense_intervals_by_pool.setdefault(pool_key, []).append(
                        (offset, offset + config.num_blocks * spec.page_size_bytes)
                    )
                else:
                    span_list = strided_intervals_by_pool.setdefault(pool_key, [])
                    for b in range(config.num_blocks):
                        start = offset + b * block_stride
                        span_list.append((start, start + spec.page_size_bytes))
            placements[name] = aliases[alias_key]

    for pool_key in set(dense_intervals_by_pool) | set(strided_intervals_by_pool):
        regions = sorted(
            dense_intervals_by_pool.get(pool_key, [])
            + strided_intervals_by_pool.get(pool_key, [])
        )
        if any(left[1] > right[0] for left, right in zip(regions, regions[1:])):
            raise ValueError("Compressed KV payloads have unsupported partial aliases")

    return ScaleLayout(payload_bytes, elements * 2, config.num_blocks, placements)


def reserve_compact_scale_memory(original, vllm_config, specs, available):
    """Two-pass budget reservation for compact compressed main KV (and split indexer).

    Pass 1 runs the planner without allocating GPU memory to obtain exact
    per-block payload and compact scale costs (accounting for hybrid Mamba/KDA
    packing and physical aliases). Pass 2 replans with the exact payload budget
    so ``payload_bytes + scale_bytes <= available``.
    """
    from vllm_iluvatar.models.deepseek_v41.indexer_kv import plan_indexer_scales

    main_formats = {
        spec.cache_dtype_str
        for worker in specs
        for spec in worker.values()
        if is_quantized_main_spec(spec)
    }
    if not main_formats:
        return original(vllm_config, specs, available)
    if len(main_formats) > 1:
        raise ValueError(f"Worker cannot mix main KV quant formats: {main_formats}")

    from ixformer.inference.functions.models.deepseek_v41.kv.common.quantized_kv_format import (
        resolve_quant_format,
    )

    fmt = resolve_quant_format(next(iter(main_formats)))
    planned = original(vllm_config, specs, available)
    reserved = []
    for config, budget in zip(planned, available, strict=True):
        if config.num_blocks <= 0:
            reserved.append(budget)
            continue
        main_layout = plan_compact_scale_layout(config, fmt)
        index_layout = plan_indexer_scales(config)
        total_scales = main_layout.scale_bytes + index_layout.nbytes
        if not total_scales:
            reserved.append(budget)
            continue
        payload = main_layout.payload_bytes
        if payload % config.num_blocks or total_scales % config.num_blocks:
            raise ValueError(
                "Compact compressed KV allocation must have integral per-block costs"
            )
        payload_per_block = payload // config.num_blocks
        scales_per_block = total_scales // config.num_blocks
        blocks = budget // (payload_per_block + scales_per_block)
        reserved.append(blocks * payload_per_block)
    return original(vllm_config, specs, reserved)


def plan_scale_layout(
    config, fmt, head_dim: int = 512, *, compact: bool | None = None
) -> ScaleLayout:
    """Mirror physical payload page placement, or allocate compact hybrid scales."""
    specs = layer_specs(config.kv_cache_groups)
    if compact is None:
        compact = _has_hybrid_state_specs(specs)
    if compact:
        return plan_compact_scale_layout(config, fmt, head_dim=head_dim)
    if config.num_blocks <= 0:
        raise ValueError("Compressed KV needs a positive physical block count")
    sizes = {tensor.size for tensor in config.kv_cache_tensors}
    if len(sizes) != 1:
        raise ValueError("Compressed KV requires one shared payload allocation")
    payload_bytes = sizes.pop()
    if payload_bytes % (config.num_blocks * PAYLOAD_PAGE_BYTES):
        raise ValueError("Compressed KV payload pool is not a 64 KiB page pattern")
    rows = fmt.rows_per_page(head_dim)
    groups = fmt.scale_groups(head_dim)
    scale_page_elements = rows * groups
    scale_bytes = payload_bytes // PAYLOAD_PAGE_BYTES * scale_page_elements * 2
    placements = {}
    for tensor in config.kv_cache_tensors:
        for index, name in enumerate(tensor.layers):
            spec = specs[name]
            if not is_quantized_main_spec(spec):
                continue
            blocks_per_page = spec.page_size_bytes // PAYLOAD_PAGE_BYTES
            storage_block = getattr(spec, "storage_block_size", None)
            kernel_rows = (
                spec.get_num_kernel_states(storage_block)
                if storage_block is not None
                else spec.num_states
            )
            if (
                spec.cache_dtype_str != fmt.name
                or spec.dtype is not torch.uint8
                or spec.state_content_size_bytes != fmt.payload_bytes(head_dim)
                or blocks_per_page < 1
                or spec.page_size_bytes % PAYLOAD_PAGE_BYTES
                or spec.num_states != rows * blocks_per_page
                or kernel_rows != rows
            ):
                raise ValueError(
                    f"{name}: incompatible compressed KV page geometry: {spec}"
                )
            offset = tensor.offset + index * tensor.layer_stride
            if offset % PAYLOAD_PAGE_BYTES or tensor.block_stride % PAYLOAD_PAGE_BYTES:
                raise ValueError(
                    f"{name}: compressed payload placement is not page aligned"
                )
            # Match create_kv_cache_views: splitting a manager page into
            # codec pages requires dense pages without inter-layer gaps.
            if blocks_per_page > 1 and tensor.block_stride != spec.page_size_bytes:
                raise ValueError(
                    f"{name}: compressed manager pages must be dense "
                    "for kernel block splitting"
                )
            placement = ScalePlacement(
                offset // PAYLOAD_PAGE_BYTES * scale_page_elements,
                tensor.block_stride
                // blocks_per_page
                // PAYLOAD_PAGE_BYTES
                * scale_page_elements,
                rows,
                groups,
                blocks_per_page,
            )
            last = (
                placement.offset_elements
                + (config.num_blocks * blocks_per_page - 1)
                * placement.block_stride_elements
                + scale_page_elements
            )
            if last * 2 > scale_bytes:
                raise ValueError(
                    f"{name}: scale view exceeds the reserved sidecar pool"
                )
            placements[name] = placement
    return ScaleLayout(payload_bytes, scale_bytes, config.num_blocks, placements)


class WorkspacePool:
    """One worker allocation with ordered stream leases and no context banks."""

    def __init__(self, tensor: torch.Tensor, *, prefill_producer: bool = False):
        if not isinstance(prefill_producer, bool):
            raise ValueError("Compressed KV producer role must be a boolean")
        if (
            tensor.dtype is not torch.uint8
            or tensor.ndim != 1
            or not tensor.is_contiguous()
            or tensor.numel() == 0
        ):
            raise ValueError(
                "Compressed KV workspace must be one nonempty contiguous 1D uint8 span"
            )
        self.storage = tensor
        self.tensor = tensor
        self.prefill_producer = prefill_producer
        self._metadata_reserved = False
        self._event = torch.cuda.Event() if tensor.is_cuda else None
        self._last_recorded_stream = None
        if self._event is not None:
            self._last_recorded_stream = torch.cuda.current_stream(tensor.device)
            self._event.record(self._last_recorded_stream)
        self._leased = False
        self._stream = None
        self._thread = None
        self._forward_depth = 0
        self._lease_capturing = False
        self.capturing = False
        self.restore = RestorePlanTracker()

    def acquire(self, *, nested: bool = False):
        @contextmanager
        def lease():
            if self._leased:
                if nested:
                    if self._thread != threading.get_ident():
                        raise RuntimeError("Nested compressed KV lease changed threads")
                    if self.tensor.is_cuda:
                        self._lease_capturing = torch.cuda.is_current_stream_capturing()
                        if (
                            not self._lease_capturing
                            and torch.cuda.current_stream(self.tensor.device)
                            != self._stream
                        ):
                            raise RuntimeError(
                                "Nested compressed KV lease changed CUDA streams"
                            )
                    yield self.tensor
                    return
                raise RuntimeError(
                    "Compressed KV workspace already has an active lease"
                )
            self._leased = True
            self._thread = threading.get_ident()
            stream = None
            try:
                if self.tensor.is_cuda:
                    self._stream = torch.cuda.current_stream(self.tensor.device)
                    # A graph captures kernel use of this buffer. Replay is
                    # ordered by the outer worker lease around execute_model,
                    # so capture must not record an external-event dependency.
                    self._lease_capturing = torch.cuda.is_current_stream_capturing()
                    if not self._lease_capturing:
                        stream = self._stream
                        # The last writer's same-stream work is already FIFO.
                        # Keep the actual stream alive; handoffs still wait on
                        # the event recorded by every noncapture release.
                        previous = self._last_recorded_stream
                        if (
                            previous is None
                            or previous.device != stream.device
                            or previous != stream
                        ):
                            stream.wait_event(self._event)
                yield self.tensor
            finally:
                if stream is not None:
                    self._event.record(stream)
                    self._last_recorded_stream = stream
                self._leased = False
                self._stream = None
                self._thread = None
                self._lease_capturing = False
                self.restore.invalidate()

        return lease()

    @contextmanager
    def forward_scope(self):
        """Reset host reuse for one eager/warmup/captured local model forward.

        CUDA Graph replay runs the preparation kernels recorded by this scope.
        Actual replay remains ordered by the separate outer worker lease.
        """
        with self.acquire(nested=True) as workspace:
            previous_capture = self.capturing
            if not self._forward_depth:
                # The entering lease already queried this exact stream. Keep
                # one forward result without another API call in eager or in
                # every attention layer. Nested worker leases are also valid
                # when graph capture starts inside the outer lease.
                self.capturing = self._lease_capturing
            self.restore.begin_forward()
            self._forward_depth += 1
            try:
                yield workspace
            finally:
                self._forward_depth -= 1
                self.capturing = previous_capture
                self.restore.invalidate()

    def read_scope(self):
        """Standalone attention gets a scope; model consumers share the outer one."""
        return (
            self.acquire(nested=True) if self._forward_depth else self.forward_scope()
        )

    def main_cache_written(self):
        self.restore.main_cache_written()

    def reserve_metadata(self, byte_count: int):
        if self._metadata_reserved:
            raise RuntimeError("Compressed workspace metadata was already reserved")
        try:
            byte_count = operator.index(byte_count)
        except TypeError as error:
            raise ValueError(
                "Compressed KV metadata bytes must be nonnegative"
            ) from error
        if byte_count < 0:
            raise ValueError("Compressed KV metadata bytes must be nonnegative")
        aligned = ((byte_count + 255) // 256) * 256
        if aligned >= self.storage.numel():
            raise ValueError("Compressed KV metadata exceeds the fixed workspace")
        metadata = self.storage[:byte_count]
        self.tensor = self.storage[aligned:]
        self._metadata_reserved = True
        return metadata


def move_quantized_records(
    rows, scale_rows, cache, scales, slots, positions, compress_ratio, *, format
) -> None:
    """Copy raw payload/FP16 bytes into paired pages without dequantization.

    Validate both planes before the fused replay writer publishes them on
    the current stream, before the caller emits its layer-ready event.
    """
    from ixformer.inference.functions.models.deepseek_v41.kv.common.quantized_kv_cache import (
        move_paged_records,
    )
    from ixformer.inference.functions.models.deepseek_v41.kv.common.quantized_kv_format import (
        resolve_quant_format,
    )

    fmt = resolve_quant_format(format)
    expected_rows = fmt.rows_per_page(512)
    if (
        rows.dtype is not torch.uint8
        or cache.dtype is not torch.uint8
        or scale_rows.dtype is not torch.float16
        or scales.dtype is not torch.float16
        or rows.ndim != 2
        or scale_rows.ndim != 2
        or cache.ndim != 3
        or scales.ndim != 3
        or rows.shape[1] != fmt.payload_bytes(512)
        or scale_rows.shape[1] != fmt.scale_groups(512)
        or cache.shape[1:] != (expected_rows, rows.shape[1])
        or scales.shape != (cache.shape[0], expected_rows, scale_rows.shape[1])
        or rows.shape[0] != scale_rows.shape[0]
        or not rows.is_contiguous()
        or not scale_rows.is_contiguous()
        or cache.stride(2) != 1
        or scales.stride(2) != 1
        or slots.dtype is not torch.int64
        or slots.ndim != 1
        or not slots.is_contiguous()
        or positions.ndim != 1
        or not positions.is_contiguous()
        or positions.dtype not in (torch.int32, torch.int64)
        or slots.numel() > rows.shape[0]
        or positions.numel() < slots.numel()
        or compress_ratio not in (1, 2)
    ):
        raise ValueError("Incompatible paired compressed-KV PP records")
    devices = {
        value.device for value in (rows, scale_rows, cache, scales, slots, positions)
    }
    if len(devices) != 1:
        raise ValueError("Paired compressed-KV PP records must share a device")
    # PP staging buffers carry capacity; slots describes this transfer's
    # effective prefix. The native writer requires one row/position per slot.
    count = slots.numel()
    move_paged_records(
        rows[:count],
        scale_rows[:count],
        cache,
        scales,
        slots,
        positions[:count],
        compress_ratio,
        format=fmt,
    )


class CompressedKVState:
    """Worker-owned scale storage, paired views, and fixed workspace."""

    def __init__(
        self,
        layout: ScaleLayout,
        fmt,
        device,
        forward_context,
        *,
        workspace_bytes: int = WORKSPACE_BYTES,
        prefill_producer: bool = False,
    ):
        workspace_bytes = _workspace_bytes(workspace_bytes)
        if not isinstance(prefill_producer, bool):
            raise ValueError("Compressed KV producer role must be a boolean")
        self.layout = layout
        self.format = fmt
        for name in layout.placements:
            if getattr(forward_context[name], "compressed_kv_format", None) != fmt:
                raise ValueError(f"{name}: worker/layer compressed format mismatch")
        # The upstream runner clears its registry before worker State release.
        # Retain the original layer bindings without copying their tensors.
        self._forward_context = dict(forward_context)
        self.scale_storage = None
        self.workspace = None
        self.scales = {}
        try:
            self.scale_storage = torch.zeros(
                layout.scale_bytes // 2, dtype=torch.float16, device=device
            )
            self.workspace = WorkspacePool(
                torch.empty(workspace_bytes, dtype=torch.uint8, device=device),
                prefill_producer=prefill_producer,
            )
            aliases = {}
            for name, placement in layout.placements.items():
                key = (
                    placement.offset_elements,
                    placement.block_stride_elements,
                    placement.blocks_per_page,
                )
                if key not in aliases:
                    aliases[key] = torch.as_strided(
                        self.scale_storage,
                        (
                            layout.num_blocks * placement.blocks_per_page,
                            placement.rows,
                            placement.groups,
                        ),
                        (placement.block_stride_elements, placement.groups, 1),
                        placement.offset_elements,
                    )
                self.scales[name] = aliases[key]
                layer = forward_context[name]
                layer.kv_cache_scales = self.scales[name]
            for layer in forward_context.values():
                if getattr(layer, "compressed_kv_format", None) == fmt:
                    layer.compressed_kv_workspace = self.workspace
        except BaseException:
            self.release()
            raise

    def bind_zeroer(self, zeroer, extra_planes=()) -> None:
        """Extend the V2 zeroer using metadata inside the reserved workspace."""
        from vllm_iluvatar.models.deepseek_v41.indexer_kv import extend_kv_zeroer

        extend_kv_zeroer(
            zeroer,
            self.layout.num_blocks,
            (*self.scales.values(), *extra_planes),
            self.workspace,
        )

    def release(self) -> None:
        for name, scale in self.scales.items():
            layer = self._forward_context[name]
            if getattr(layer, "kv_cache_scales", None) is scale:
                layer.kv_cache_scales = None
        for layer in self._forward_context.values():
            if getattr(layer, "compressed_kv_workspace", None) is self.workspace:
                layer.compressed_kv_workspace = None
        self.scales.clear()
        self.scale_storage = None
        self.workspace = None
        self._forward_context.clear()


def _matches_dsv41_wire_dialect(vllm_config: Any) -> bool:
    from vllm_iluvatar.distributed.kv_transfer.kv_connector.v1.ilu_nixl_common.fp8_hetero.wire_dialect_policy import (
        extract_wire_model_type,
    )

    raw_model_type = extract_wire_model_type(vllm_config)
    return raw_model_type is not None and raw_model_type.lower() in (
        "deepseek_v41",
        "deepseek_v41_text",
    )


def _register_dsv41_compressed_kv_policy() -> None:
    from vllm_iluvatar.distributed.kv_transfer.kv_connector.v1.ilu_nixl_common.fp8_hetero.wire_dialect_policy import (
        WIRE_DIALECT_DSV41_584,
        FP8WireDialectPolicy,
        register_fp8_wire_dialect_policy,
    )
    from vllm_iluvatar.ilu_patch.dsv41_utils import is_ilu_dsv41_config

    register_compressed_kv_policy(
        CompressedKVPolicy(
            name="deepseek_v41",
            matches=is_ilu_dsv41_config,
            raw_format_name=_dsv41_raw_format_name,
            resolve_format=lambda _cfg: main_kv_format(),
            compact_scales=False,
            validate_worker=_validate_dsv41_compressed_kv_worker,
            retained_mapper_bytes=_dsv41_retained_mapper_bytes,
        )
    )
    register_fp8_wire_dialect_policy(
        FP8WireDialectPolicy(
            name="deepseek_v41",
            matches=_matches_dsv41_wire_dialect,
            dialect=WIRE_DIALECT_DSV41_584,
        )
    )


_register_dsv41_compressed_kv_policy()
