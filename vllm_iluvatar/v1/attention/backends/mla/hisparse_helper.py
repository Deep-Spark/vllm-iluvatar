# SPDX-License-Identifier: Apache-2.0
"""Shared HiSparse layer helpers (Eng-2 read + register/write/notify).

DSv3.2 / GLM / HYV4 each call a different sparse MLA kernel and q layout, but
the residency steps and index-group wiring are the same:

* register: shared ``SparseMLAIndexGroupBuilder`` → per-layer handle
* notify: ``record_logical_topk_ready`` after the indexer runs
* write: ``prepare_group`` / ``write_target`` / mirror / ``finish_kv_update``
* decode: logical top-k → physical + ``physical_kv_cache`` (hot/resident slab)
* prefill: all-resident fast path reuses decode; else ``stage_prefill_rows``
  + remap top-k onto the staging block table

Kernel invocation and KV *insert* ops stay in each model.
"""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass
from typing import Any

import torch
from vllm.config import VllmConfig
from vllm.v1.attention.backends.mla.index_group import (
    HiSparseMLAIndexGroup,
    SparseMLAIndexGroupBuilder,
    get_sparse_mla_index_group_max_rows,
)
from vllm.v1.attention.backends.mla.sparse_utils import (
    triton_convert_req_index_to_global_index,
)

from vllm_iluvatar.v1.attention.backends.mla.index_group import hisparse_config_or_none


def require_hisparse_index_group_builder(
    index_group_builder: object | None,
    topk_indices_buffer: torch.Tensor | None,
    vllm_config: VllmConfig,
) -> None:
    """Fail closed when HiSparse is on but the model omitted a shared builder.

    A per-layer fallback would allocate one ``HiSparseMLAIndexGroup`` (and hot
    cache) per layer instead of sharing across the sparse MLA stack.
    """
    if index_group_builder is not None or topk_indices_buffer is None:
        return
    if hisparse_config_or_none(vllm_config) is None:
        return
    raise RuntimeError(
        "HiSparse requires a model-level SparseMLAIndexGroupBuilder; "
        "refusing to invent a per-layer builder. Pass index_group_builder "
        "from the model, or disable HiSparse."
    )


def make_hisparse_index_group_builder(
    vllm_config: VllmConfig,
    topk_indices_buffer: torch.Tensor | None,
) -> SparseMLAIndexGroupBuilder | None:
    """Model-level builder when HiSparse is on; else ``None``.

    Caps workspace via ``get_sparse_mla_index_group_max_rows`` (uncapped
    defaults to max_num_batched_tokens, ~64MB/group).
    """
    if topk_indices_buffer is None or hisparse_config_or_none(vllm_config) is None:
        return None
    return SparseMLAIndexGroupBuilder(
        topk_indices_buffer,
        get_sparse_mla_index_group_max_rows(vllm_config),
    )


def register_hisparse_index_group(
    *,
    vllm_config: VllmConfig,
    index_group_builder: SparseMLAIndexGroupBuilder | None,
    topk_indices_buffer: torch.Tensor | None,
    is_index_producing_layer: bool,
    head_size: int,
    kv_cache_dtype: str,
    strict_shared_builder: bool = False,
) -> tuple[Any, int, Any]:
    """Register into a shared index group; return ``(group, index, cache)``.

    ``cache`` is the per-layer ``hisparse_cache`` handle when the group is a
    ``HiSparseMLAIndexGroup``, else ``None``.

    ``strict_shared_builder``: HYV4 fail-closed (no invent). When False
    (DSv3.2 / GLM), invent a capped builder if HiSparse is on but the model
    forgot to pass one.
    """
    if strict_shared_builder:
        require_hisparse_index_group_builder(
            index_group_builder, topk_indices_buffer, vllm_config
        )
    elif index_group_builder is None:
        index_group_builder = make_hisparse_index_group_builder(
            vllm_config, topk_indices_buffer
        )
    if index_group_builder is None:
        return None, 0, None
    index_group, index_group_index = index_group_builder.register_layer(
        is_index_producing_layer,
        vllm_config,
        head_size=head_size,
        kv_cache_dtype=kv_cache_dtype,
    )
    hisparse_cache = None
    if isinstance(index_group, HiSparseMLAIndexGroup):
        hisparse_cache = index_group.cache(index_group_index)
    return index_group, index_group_index, hisparse_cache


def hisparse_attend_segments(
    num_tokens: int,
    num_decode_tokens: int,
    *,
    hisparse: bool,
) -> list[tuple[int, int, str | None]]:
    """Split a batch into ``(start, end, mode)`` for sparse attend.

    ``mode`` is ``None`` (baseline full batch), ``\"decode\"``, or ``\"prefill\"``.
    """
    if not hisparse:
        return [(0, num_tokens, None)]
    num_decode = min(num_decode_tokens, num_tokens)
    segments: list[tuple[int, int, str | None]] = []
    if num_decode > 0:
        segments.append((0, num_decode, "decode"))
    if num_tokens > num_decode:
        segments.append((num_decode, num_tokens, "prefill"))
    return segments


def notify_logical_topk_ready_if_hisparse(mla_attn: Any) -> None:
    """Call ``record_logical_topk_ready`` when this layer has a HiSparse handle.

    Prefers ``mla_attn.impl`` (HYV4 / community MLAAttention); else the layer
    itself (DSv3.2 / GLM self-contained SparseMLA).
    """
    if getattr(mla_attn, "hisparse_cache", None) is None:
        return
    impl = getattr(mla_attn, "impl", None)
    target = (
        impl
        if impl is not None and hasattr(impl, "record_logical_topk_ready")
        else mla_attn
    )
    target.record_logical_topk_ready()


@dataclass
class HiSparseKvWriteCtx:
    """Result of ``begin_hisparse_kv_write`` (read + write destinations)."""

    cache: Any
    attn_kv: torch.Tensor
    write_kv: torch.Tensor | None
    write_slots: torch.Tensor | None
    num_write_rows: int


def hisparse_all_resident_prefill_fast_path(cache, num_decode_tokens: int) -> bool:
    """Pure-prefill batch whose context pages are all still GPU-resident.

    Matches upstream FlashAttention / FlashInfer sparse MLA: skip full-context
    ``host_staging_plan`` gather and attend via
    ``convert_logical_to_physical_topk`` + ``physical_kv_cache`` (resident/hot
    share one HMA pool). Mixed decode+prefill batches still stage.
    """
    return num_decode_tokens == 0 and bool(cache.all_context_pages_resident)


def hisparse_require_host_staging_plan(attn_metadata: Any) -> None:
    prefill = getattr(attn_metadata, "prefill", None)
    if prefill is None or getattr(prefill, "host_staging_plan", None) is None:
        raise RuntimeError(
            "HiSparse prefill requires host_staging_plan; refusing "
            "resident+host block_table fallback (wrong slots / stride)."
        )


def hisparse_decode_kv_and_topk(
    index_group: HiSparseMLAIndexGroup,
    index_group_index: int,
    logical_topk: torch.Tensor,
    attn_metadata: Any,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    physical_topk, topk_length = index_group.convert_logical_to_physical_topk(
        index_group_index,
        logical_topk,
        attn_metadata,
        block_stride_rows=None,
        return_valid_counts=True,
    )
    hot_kv = index_group.physical_kv_cache(index_group_index)
    return hot_kv, physical_topk, topk_length


def hisparse_prefill_kv_and_topk(
    index_group: HiSparseMLAIndexGroup,
    index_group_index: int,
    logical_topk: torch.Tensor,
    attn_metadata: Any,
    *,
    host_kv: torch.Tensor,
    layer_cache: Any,
    num_decode_tokens: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Resolve prefill KV + physical top-k (fast path or staging)."""
    if hisparse_all_resident_prefill_fast_path(layer_cache, num_decode_tokens):
        return hisparse_decode_kv_and_topk(
            index_group, index_group_index, logical_topk, attn_metadata
        )

    hisparse_require_host_staging_plan(attn_metadata)
    staged, block_table, req_ids = index_group.stage_prefill_rows(
        index_group_index,
        host_kv,
        attn_metadata,
    )
    topk_indices, topk_length = triton_convert_req_index_to_global_index(
        req_ids,
        block_table,
        logical_topk,
        BLOCK_SIZE=attn_metadata.block_size,
        NUM_TOPK_TOKENS=logical_topk.shape[1],
        return_valid_counts=True,
    )
    return staged, topk_indices, topk_length


class IluHiSparseMixin:
    """Opt-in helpers for layers that own ``index_group`` / top-k buffer.

    Expected attributes after ``init_hisparse_index_group``: ``index_group``,
    ``index_group_index``, ``hisparse_cache``, plus ``topk_indices_buffer`` /
    usually ``kv_cache`` for the read helpers.
    """

    def init_hisparse_index_group(
        self,
        *,
        vllm_config: VllmConfig,
        index_group_builder: SparseMLAIndexGroupBuilder | None,
        topk_indices_buffer: torch.Tensor | None,
        is_index_producing_layer: bool,
        head_size: int,
        kv_cache_dtype: str,
        strict_shared_builder: bool = False,
    ) -> None:
        """Register into the shared index group; set layer HiSparse attrs."""
        (
            self.index_group,
            self.index_group_index,
            self.hisparse_cache,
        ) = register_hisparse_index_group(
            vllm_config=vllm_config,
            index_group_builder=index_group_builder,
            topk_indices_buffer=topk_indices_buffer,
            is_index_producing_layer=is_index_producing_layer,
            head_size=head_size,
            kv_cache_dtype=kv_cache_dtype,
            strict_shared_builder=strict_shared_builder,
        )

    def record_logical_topk_ready(self) -> None:
        """Signal indexer top-k is ready for HiSparse side-stream convert/swap."""
        if self.index_group is not None:
            self.index_group.set_logical_topk_ready(self.index_group_index)

    def hisparse_read_enabled(self) -> bool:
        """True when this layer should take the HiSparse decode/prefill read path."""
        cache = getattr(self, "hisparse_cache", None)
        return cache is not None and isinstance(self.index_group, HiSparseMLAIndexGroup)

    def _kv_write_targets(
        self,
        cache: Any,
        write_kv: torch.Tensor,
        write_slots: torch.Tensor,
        num_rows: int,
    ) -> Iterator[tuple[torch.Tensor, torch.Tensor]]:
        """Primary insert destination, then optional HiSparse connector mirror."""
        yield write_kv, write_slots
        if cache is None:
            return
        mirror = cache.mirror_write_target(num_rows)
        if mirror is not None:
            yield mirror

    def begin_hisparse_kv_write(
        self,
        attn_metadata: Any,
        *,
        num_input_rows: int,
        slot_mapping: torch.Tensor,
        baseline_write_slots: torch.Tensor | None = None,
        baseline_num_write_rows: int | None = None,
    ) -> HiSparseKvWriteCtx:
        """Prepare group / write_target (or baseline GPU cache destinations).

        ``baseline_*`` customize the non-HiSparse path (DSv3.2 uses the full
        ``slot_mapping``; GLM slices to ``num_actual_toks``).
        """
        attn_kv = self.kv_cache
        cache = getattr(self, "hisparse_cache", None)
        write_kv: torch.Tensor | None = None
        write_slots: torch.Tensor | None = None
        num_write_rows = 0
        if cache is not None:
            if cache.runtime.is_group_leader:
                cache.prepare_group_for_batch(attn_metadata)
            if cache.view is not None:
                attn_kv = cache.view.cache
            if not cache.dummy_batch and cache.view is not None:
                write_kv, write_slots, num_write_rows = cache.write_target(
                    num_input_rows, slot_mapping.numel()
                )
        elif attn_kv.numel() > 0:
            write_kv = attn_kv
            write_slots = (
                slot_mapping if baseline_write_slots is None else baseline_write_slots
            )
            num_write_rows = (
                num_input_rows
                if baseline_num_write_rows is None
                else baseline_num_write_rows
            )
        return HiSparseKvWriteCtx(
            cache=cache,
            attn_kv=attn_kv,
            write_kv=write_kv,
            write_slots=write_slots,
            num_write_rows=num_write_rows,
        )

    def end_hisparse_kv_write(self, cache: Any) -> None:
        """Finish HiSparse KV update (no-op when ``cache`` is None)."""
        if cache is not None:
            cache.finish_kv_update()

    def _resolve_hisparse_attend_kv_topk(
        self,
        attn_metadata: Any,
        *,
        topk_offset: int,
        num_tokens: int,
        hisparse: str,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
        """HiSparse arms of attend KV/top-k resolve (``decode`` / ``prefill``)."""
        if hisparse == "prefill":
            return self._hisparse_prefill_kv_topk(
                attn_metadata,
                topk_offset=topk_offset,
                num_tokens=num_tokens,
                num_decode_tokens=attn_metadata.num_decode_tokens,
            )
        if hisparse == "decode":
            return self._hisparse_decode_kv_topk(
                attn_metadata, topk_offset=topk_offset, num_tokens=num_tokens
            )
        raise ValueError(f"hisparse must be 'decode'/'prefill', got {hisparse!r}")

    def _hisparse_decode_kv_topk(
        self,
        attn_metadata: Any,
        *,
        topk_offset: int,
        num_tokens: int,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        assert isinstance(self.index_group, HiSparseMLAIndexGroup)
        logical_topk = self.topk_indices_buffer[topk_offset : topk_offset + num_tokens]
        return hisparse_decode_kv_and_topk(
            self.index_group,
            self.index_group_index,
            logical_topk,
            attn_metadata,
        )

    def _hisparse_prefill_kv_topk(
        self,
        attn_metadata: Any,
        *,
        topk_offset: int,
        num_tokens: int,
        num_decode_tokens: int | None = None,
        host_kv: torch.Tensor | None = None,
        layer_cache: Any | None = None,
        logical_topk: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        assert isinstance(self.index_group, HiSparseMLAIndexGroup)
        if logical_topk is None:
            logical_topk = self.topk_indices_buffer[
                topk_offset : topk_offset + num_tokens
            ]
        if host_kv is None:
            host_kv = self.kv_cache
        if layer_cache is None:
            layer_cache = self.hisparse_cache
            assert layer_cache is not None
        # Prefer an explicit decode count; do not silently reuse topk_offset
        # (buffer slice) as the all-resident / staging split.
        if num_decode_tokens is None:
            num_decode_tokens = int(
                getattr(attn_metadata, "num_decode_tokens", topk_offset)
            )
        return hisparse_prefill_kv_and_topk(
            self.index_group,
            self.index_group_index,
            logical_topk,
            attn_metadata,
            host_kv=host_kv,
            layer_cache=layer_cache,
            num_decode_tokens=num_decode_tokens,
        )
