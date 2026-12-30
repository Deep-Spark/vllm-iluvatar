# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Worker-side PP, GLM-5.3-Flash, and DeepSeek-V4.1 registration & pairing mixin."""

from __future__ import annotations

import queue
import time
from collections import defaultdict
from collections.abc import Callable
from contextlib import suppress
from typing import Any

import numpy as np
from vllm.distributed.kv_transfer.kv_connector.utils import EngineTransferInfo
from vllm.distributed.kv_transfer.kv_connector.v1.base import (
    KVConnectorTransferResults,
)
from vllm.distributed.kv_transfer.kv_connector.v1.nixl.tp_mapping import (
    _is_attention_spec,
    _is_ssm_spec,
    compute_tp_mapping,
)
from vllm.logger import init_logger
from vllm.model_executor.models.utils import extract_layer_index
from vllm.v1.kv_cache_interface import (
    MLAAttentionSpec,
    SlidingWindowMLASpec,
    UniformTypeKVCacheSpecs,
)

from vllm_iluvatar.models.glm5next.state_layout import (
    is_glm5next_config,
    registered_layout,
)

from ..ilu_nixl_common.dsv41 import (
    effective_pp_producers,
    is_predictably_skipped_dsv41_stage,
    resolve_wire_format_tags,
    source_layer_pp_targets,
    validate_dsv41_peer_handshake,
    wire_dsv41_layout,
)
from ..ilu_nixl_common.handshake_validation import validate_remote_num_blocks
from ..ilu_nixl_common.memory_registration import MemoryRegistrationPlanner
from ..ilu_nixl_common.pp_topology import (
    is_mtp_layer_name,
    parse_pp_stage_layer_sets,
    pp_total_layers,
)
from ..ilu_nixl_common.semantic_pairing import (
    build_mamba_hma_transfer_routes,
    cache_kind_from_layer_name,
    pp_layer_range,
    region_ids_for_layer_set,
    region_ids_for_mtp_layers,
    regions_by_id,
    select_pp_regions_and_pairings,
    target_pp_ranks,
    transfer_identity,
    validate_pp_hma_region_lengths,
    validate_pp_region_lengths,
)
from ..ilu_nixl_common.virtual_packed_reg import (
    build_region_ids_by_group,
    exclusive_cumsum,
    is_mtp_layer_in_groups,
    layer_specs_for_config,
    layer_to_groups,
    metadata_uses_virtual_packed_regions,
    transfer_groups_of,
)
from .chunk_tracker import canonical_base_req_id
from .metadata import (
    HmaTransferRoute,
    IluNixlPushAgentMetadata,
    IluNixlPushTransferRegion,
    RegionPairing,
    resolve_push_registration_timeout,
)
from .registration import _sharded_attention_group_idx, resolve_mamba_aux_sizes
from .xfer_plan import CompiledXferPlan, compile_xfer_plan, nixl_block_size_ratio

logger = init_logger(__name__)


class IluNixlPushWorkerMixin:
    """Heterogeneous PP/HMA/V4.1/Mamba region mapping shared by the push worker."""

    @staticmethod
    def _pp_layer_range(
        pp_split: str,
        pp_rank: int,
        layer_region_ids: dict[str, list[int]] | None = None,
    ) -> tuple[int, int]:
        return pp_layer_range(pp_split, pp_rank, layer_region_ids)

    def _mtp_enabled(self) -> bool:
        speculative_config = getattr(
            getattr(self, "vllm_config", None), "speculative_config", None
        )
        if (
            speculative_config is not None
            and getattr(speculative_config, "method", None) == "dspark"
        ):
            return False
        kv_cache_config = getattr(self, "kv_cache_config", None)
        for group in getattr(kv_cache_config, "kv_cache_groups", ()):
            layer_names = getattr(group, "layer_names", ())
            is_eagle = bool(getattr(group, "is_eagle_group", False))
            if is_eagle or any(
                is_mtp_layer_name(layer_name) for layer_name in layer_names
            ):
                return True
        return (
            speculative_config is not None
            and getattr(speculative_config, "method", None) == "mtp"
        )

    @classmethod
    def _target_pp_ranks(
        cls,
        local_pp_split: str,
        local_pp_rank: int,
        remote_pp_split: str,
        local_layer_region_ids: dict[str, list[int]] | None = None,
        *,
        dsv41_layout=None,
        kv_layer_end: int | None = None,
    ) -> list[int]:
        if (
            dsv41_layout is not None
            and getattr(dsv41_layout, "swa_bounded_replay", False)
            and getattr(dsv41_layout, "kv_source_layers", ())
        ):
            local_start, local_end = pp_layer_range(
                local_pp_split, local_pp_rank, local_layer_region_ids
            )
            targets = source_layer_pp_targets(
                local_start,
                local_end,
                remote_pp_split,
                dsv41_layout=dsv41_layout,
                kv_layer_end=kv_layer_end,
            )
            if targets is not None:
                return list(targets)
        return target_pp_ranks(
            local_pp_split,
            local_pp_rank,
            remote_pp_split,
            local_layer_region_ids,
        )

    def _is_predictable_empty_producer(self) -> bool:
        return is_predictably_skipped_dsv41_stage(getattr(self, "dsv41_layout", None))

    def _effective_pp_producers_for_remote(
        self, dst_engine_id: str, remote_pp_rank: int
    ) -> int:
        remote_pp_split = self._remote_pp_split_by_engine[dst_engine_id]
        dsv41 = getattr(self, "dsv41_layout", None)
        return effective_pp_producers(
            consumer_pp_rank=remote_pp_rank,
            consumer_pp_split=remote_pp_split,
            producer_pp_split=self.pp_split,
            dsv41_layout=dsv41,
            kv_layer_end=dsv41.kv_layer_end if dsv41 is not None else None,
        )

    @staticmethod
    def _cache_kind_from_layer_name(layer_name: str) -> str:
        return cache_kind_from_layer_name(layer_name)

    @classmethod
    def _transfer_identity(cls, layer_name: str, group_idx: int | None = None) -> str:
        return transfer_identity(layer_name, group_idx)

    @staticmethod
    def _layer_specs_for_config(kv_cache_config) -> dict[str, Any]:
        return layer_specs_for_config(kv_cache_config)

    def _should_split_virtual_region(self) -> bool:
        return bool(
            self.transfer_topo is not None
            and getattr(self.transfer_topo, "virtually_split_kv_in_blocks", False)
            and not self._has_mamba
        )

    def _actual_to_virtual_region_ids(self) -> dict[int, list[int]]:
        mapping: dict[int, list[int]] = {}
        next_region_id = 0
        for actual_region_id in range(len(self.block_len_per_layer)):
            mapping[actual_region_id] = [next_region_id]
            next_region_id += 1
            if IluNixlPushWorkerMixin._should_split_virtual_region(
                self
            ) and not self._is_region_replicated(actual_region_id):
                mapping[actual_region_id].append(next_region_id)
                next_region_id += 1
        return mapping

    def _build_layer_region_ids_from_kv_caches(
        self, kv_caches: dict[str, Any]
    ) -> dict[str, list[int]]:
        assert self.transfer_topo is not None
        xfer_buffers = self.host_xfer_buffers if self.use_host_buffer else kv_caches
        base_addrs = self.kv_caches_base_addr[self.engine_id][self.tp_rank]
        base_addr_to_actual_region: dict[int, int] = {}
        for region_id, base_addr in enumerate(base_addrs):
            base_addr_to_actual_region.setdefault(base_addr, region_id)
        explicit_region_by_layer = (
            getattr(self, "_explicit_layer_region_id", None) or {}
        )
        actual_to_virtual = self._actual_to_virtual_region_ids()

        layer_region_ids: dict[str, list[int]] = defaultdict(list)
        for layer_name, cache in xfer_buffers.items():
            if self._layer_specs.get(layer_name) is None:
                continue
            actual_region_id = explicit_region_by_layer.get(layer_name)
            if actual_region_id is None:
                actual_region_id = base_addr_to_actual_region.get(cache.data_ptr())
            if actual_region_id is None:
                continue
            for region_id in actual_to_virtual[actual_region_id]:
                if region_id not in layer_region_ids[layer_name]:
                    layer_region_ids[layer_name].append(region_id)

        return dict(layer_region_ids)

    def _build_region_ids_by_group(
        self, layer_region_ids: dict[str, list[int]]
    ) -> list[np.ndarray]:
        return build_region_ids_by_group(
            self.kv_cache_config,
            layer_region_ids,
            int(getattr(self, "num_regions", 0)),
        )

    def _block_len_for_virtual_region(self, region_id: int) -> int:
        next_region_id = 0
        for actual_region_id, block_len in enumerate(self.block_len_per_layer):
            if region_id == next_region_id:
                if IluNixlPushWorkerMixin._should_split_virtual_region(
                    self
                ) and not self._is_region_replicated(actual_region_id):
                    return block_len // 2
                return block_len
            next_region_id += 1
            if IluNixlPushWorkerMixin._should_split_virtual_region(
                self
            ) and not self._is_region_replicated(actual_region_id):
                if region_id == next_region_id:
                    return block_len // 2
                next_region_id += 1
        return self.block_len_per_layer[region_id]

    def _build_hma_transfer_regions(
        self,
        layer_region_ids: dict[str, list[int]],
        region_ids_by_group: list[np.ndarray],
    ) -> list[IluNixlPushTransferRegion]:
        region_to_layers: dict[int, list[str]] = defaultdict(list)
        for layer_name, region_ids in layer_region_ids.items():
            for region_id in region_ids:
                region_to_layers[int(region_id)].append(layer_name)

        region_to_groups: dict[int, list[int]] = defaultdict(list)
        for group_idx, group_region_ids in enumerate(region_ids_by_group):
            for region_id in group_region_ids:
                region_to_groups[int(region_id)].append(group_idx)

        layer_groups = layer_to_groups(self.kv_cache_config)
        t_groups = transfer_groups_of(self.kv_cache_config)
        layer_specs = layer_specs_for_config(self.kv_cache_config)
        region_num_blocks_list = getattr(self, "region_num_blocks", None)
        default_num_blocks = int(getattr(self, "num_blocks", 0))
        kv_caches = getattr(self, "device_kv_caches", {}) or {}
        scale_caches = getattr(self, "_registered_scale_caches", None) or {}
        logical_num_blocks = int(
            getattr(self, "_logical_num_blocks", default_num_blocks)
            or default_num_blocks
        )

        def _spec_and_cache(name: str):
            if name.endswith(".kv_cache_scales"):
                base_name = name.removesuffix(".kv_cache_scales")
                return layer_specs.get(base_name), scale_caches.get(base_name)
            return layer_specs.get(name), kv_caches.get(name)

        transfer_regions: list[IluNixlPushTransferRegion] = []
        for region_id in sorted(region_to_layers):
            shared_by = sorted(set(region_to_layers[region_id]))
            layer_indices: list[int] = []
            cache_kinds: set[str] = set()
            identities: set[str] = set()
            identity_groups: dict[str, list[int]] = defaultdict(list)
            state_layouts = {}
            for layer_name in shared_by:
                is_scale = layer_name.endswith(".kv_cache_scales")
                base_name = (
                    layer_name.removesuffix(".kv_cache_scales")
                    if is_scale
                    else layer_name
                )
                with suppress(AssertionError, ValueError):
                    layer_indices.append(extract_layer_index(layer_name))
                cache_kinds.add(cache_kind_from_layer_name(layer_name))
                ident = transfer_identity(
                    layer_name,
                    is_mtp=is_mtp_layer_in_groups(
                        layer_name, layer_groups, t_groups, layer_specs
                    ),
                )
                identities.add(ident)
                if not is_scale and is_glm5next_config(
                    getattr(self, "vllm_config", None)
                ):
                    layout = registered_layout(
                        self.vllm_config,
                        layer_name,
                        layer_specs.get(layer_name),
                        kv_caches.get(layer_name),
                        self.world_size,
                        self._conv_decomp,
                    )
                    if layout is not None:
                        state_layouts[ident] = layout
                groups_for_layer = layer_groups.get(layer_name) or layer_groups.get(
                    base_name, []
                )
                for group_idx in groups_for_layer:
                    if group_idx not in identity_groups[ident]:
                        identity_groups[ident].append(group_idx)

            attn_pair = next(
                (
                    (spec, cache, name)
                    for name in shared_by
                    for spec, cache in (_spec_and_cache(name),)
                    if spec is not None and _is_attention_spec(type(spec))
                ),
                None,
            )
            if attn_pair is not None:
                sample_spec, sample_cache, sample_name = attn_pair
            else:
                sample_name = next(
                    (
                        name
                        for name in shared_by
                        if _spec_and_cache(name)[0] is not None
                    ),
                    shared_by[0],
                )
                sample_spec, sample_cache = _spec_and_cache(sample_name)
            block_tokens = int(getattr(sample_spec, "block_size", 0) or 0)
            reg_num_blocks = (
                int(region_num_blocks_list[region_id])
                if region_num_blocks_list is not None
                and region_id < len(region_num_blocks_list)
                else default_num_blocks
            )
            kernel_blocks = 1
            if (
                sample_cache is not None
                and sample_spec is not None
                and logical_num_blocks > 0
            ):
                with suppress(ValueError):
                    kernel_blocks = MemoryRegistrationPlanner.kernel_blocks_per_block(
                        layer_name=sample_name,
                        tensor=sample_cache,
                        spec=sample_spec,
                        num_blocks=logical_num_blocks,
                    )
            physical_per_logical = int(
                getattr(self, "_physical_blocks_per_logical_kv_block", 1) or 1
            )
            kernel_page_tokens = int(getattr(self, "block_size", 0) or 0)
            region_page_ratios = getattr(self, "_region_page_ratios", ())
            if (
                kernel_blocks == 1
                and region_id < len(region_page_ratios)
                and int(region_page_ratios[region_id]) > 1
            ):
                kernel_blocks = int(region_page_ratios[region_id])
            elif (
                kernel_blocks == 1
                and physical_per_logical > 1
                and kernel_page_tokens > 0
                and block_tokens == kernel_page_tokens * physical_per_logical
                and sample_spec is not None
                and _is_attention_spec(type(sample_spec))
            ):
                kernel_blocks = physical_per_logical
            block_len = IluNixlPushWorkerMixin._block_len_for_virtual_region(
                self, region_id
            )
            block_stride = (
                int(self.block_stride_per_layer[region_id])
                if hasattr(self, "block_stride_per_layer")
                and region_id < len(self.block_stride_per_layer)
                else block_len
            )
            for name in shared_by:
                layout = state_layouts.get(transfer_identity(name))
                if layout is not None:
                    # The native descriptor advances in physical pages while
                    # kernel views advance one scheduler block at a time.
                    page_stride = block_stride * physical_per_logical
                    if page_stride != layer_specs[name].page_size_bytes:
                        raise ValueError(
                            f"{name}: Push descriptor stride differs from state view"
                        )
                    if layout.kind == "k_gate_mod_ring" and block_len != block_stride:
                        raise ValueError(f"{name}: ring spans noncontiguous Push pages")
            transfer_regions.append(
                IluNixlPushTransferRegion(
                    region_id=region_id,
                    block_len=block_len,
                    shared_by=shared_by,
                    layer_indices=sorted(set(layer_indices)),
                    group_ids=sorted(set(region_to_groups.get(region_id, []))),
                    cache_kinds=sorted(cache_kinds),
                    identities=sorted(identities),
                    state_layouts=state_layouts or None,
                    physical_backing_id=region_id,
                    byte_offset=0,
                    block_stride=block_stride,
                    kernel_blocks=kernel_blocks,
                    block_tokens=block_tokens,
                    num_blocks=reg_num_blocks,
                    identity_groups={k: sorted(v) for k, v in identity_groups.items()},
                )
            )
        if transfer_regions:
            r0 = transfer_regions[0]
            logger.info(
                "[push-reg] regions=%d r0=(id=%s tokens=%s kblocks=%s blen=%s "
                "phys_per_log=%s bsize=%s ident=%s)",
                len(transfer_regions),
                r0.region_id,
                r0.block_tokens,
                r0.kernel_blocks,
                r0.block_len,
                getattr(self, "_physical_blocks_per_logical_kv_block", None),
                getattr(self, "block_size", None),
                r0.identities,
            )
        return transfer_regions

    def _normalize_single_pp_split(
        self, layer_region_ids: dict[str, list[int]]
    ) -> None:
        if getattr(self, "pp_world_size", 1) > 1 or self.pp_split not in ("", "0"):
            return
        model_config = getattr(self, "model_config", None)
        total_layers = (
            model_config.get_total_num_hidden_layers()
            if model_config is not None
            and hasattr(model_config, "get_total_num_hidden_layers")
            else 0
        )
        if total_layers <= 0:
            max_layer_idx = -1
            for layer_name in layer_region_ids:
                try:
                    max_layer_idx = max(max_layer_idx, extract_layer_index(layer_name))
                except (AssertionError, ValueError):
                    continue
            total_layers = max_layer_idx + 1
        if total_layers <= 0:
            total_layers = len(self.block_len_per_layer)
        if total_layers > 0:
            self.pp_split = str(total_layers)

    def _validate_pp_selected_region_lengths(
        self,
        nixl_agent_meta: IluNixlPushAgentMetadata,
        selected_local_region_ids: list[int],
        selected_remote_region_ids: list[int],
        remote_tp_size: int,
        remote_kv_replicated: bool | None = None,
    ) -> None:
        assert self.transfer_topo is not None
        tp_ratio = self.transfer_topo.tp_ratio(remote_tp_size)
        block_size_ratio = self.transfer_topo.block_size_ratio(
            nixl_agent_meta.block_size
        )
        model_replicated = self.use_mla or (
            self.transfer_topo.is_kv_replicated(nixl_agent_meta.engine_id)
            if remote_kv_replicated is None
            else remote_kv_replicated
        )
        replicated_region_ids = {
            region_id
            for region_id in selected_local_region_ids
            if self._is_region_replicated(region_id)
        }
        validate_pp_region_lengths(
            local_block_lens=self.block_len_per_layer,
            remote_block_lens=nixl_agent_meta.block_lens,
            selected_local_region_ids=selected_local_region_ids,
            selected_remote_region_ids=selected_remote_region_ids,
            tp_ratio=tp_ratio,
            block_size_ratio=block_size_ratio,
            replicated_region_ids=replicated_region_ids,
            model_replicated=model_replicated,
        )

    def _validate_pp_hma_region_lengths(
        self,
        nixl_agent_meta: IluNixlPushAgentMetadata,
        local_region_ids_by_group: list[np.ndarray],
        remote_region_ids_by_group: list[np.ndarray],
        selected_remote_region_ids: list[int],
        remote_tp_size: int = 1,
        routes: list[HmaTransferRoute] | None = None,
        pairings: list[RegionPairing] | None = None,
    ) -> None:
        if getattr(self, "_hetero_cfg", None) is not None and self._hetero_cfg.enabled:
            validate_pp_hma_region_lengths(
                local_block_lens=self.block_len_per_layer,
                remote_block_lens=nixl_agent_meta.block_lens,
                local_region_ids_by_group=local_region_ids_by_group,
                remote_region_ids_by_group=remote_region_ids_by_group,
                selected_remote_region_ids=selected_remote_region_ids,
                block_size_ratio=1,
                routes=routes,
                pairings=pairings,
            )
            return

        assert self.transfer_topo is not None
        block_size_ratio = nixl_block_size_ratio(
            self.transfer_topo.block_size, nixl_agent_meta.block_size
        )
        tp_ratio = self.transfer_topo.tp_ratio(remote_tp_size)
        kv_head_ratio: int | None = None
        total_kv_heads = getattr(self.transfer_topo, "total_num_kv_heads", 0)
        if not getattr(self, "use_mla", False) and total_kv_heads > 0:
            local_kv_heads = max(1, total_kv_heads // self.world_size)
            remote_kv_heads = max(1, total_kv_heads // remote_tp_size)
            kv_head_ratio = (
                remote_kv_heads // local_kv_heads
                if remote_kv_heads >= local_kv_heads
                else -(local_kv_heads // remote_kv_heads)
            )
        kv_head_ratio_by_region: dict[int, int] = {}
        region_gids = getattr(self, "region_group_ids", None) or ()
        if not getattr(self, "use_mla", False) and region_gids:
            for rid, gid in enumerate(region_gids):
                if gid < 0:
                    continue
                grp_heads = self._group_total_kv_heads(int(gid))
                if grp_heads > 0:
                    l_heads = max(1, grp_heads // self.world_size)
                    r_heads = max(1, grp_heads // remote_tp_size)
                    kv_head_ratio_by_region[rid] = (
                        r_heads // l_heads
                        if r_heads >= l_heads
                        else -(l_heads // r_heads)
                    )
        replicated_region_ids = {
            rid
            for rid in range(len(self.block_len_per_layer))
            if self._is_region_replicated(rid)
        }
        hybrid_mla_mamba = bool(
            getattr(self, "_has_mamba", False) and getattr(self, "use_mla", False)
        )
        validate_pp_hma_region_lengths(
            local_block_lens=self.block_len_per_layer,
            remote_block_lens=nixl_agent_meta.block_lens,
            local_region_ids_by_group=local_region_ids_by_group,
            remote_region_ids_by_group=remote_region_ids_by_group,
            selected_remote_region_ids=selected_remote_region_ids,
            block_size_ratio=block_size_ratio,
            tp_ratio=tp_ratio,
            kv_head_ratio=kv_head_ratio,
            kv_head_ratio_by_region=kv_head_ratio_by_region or None,
            replicated_region_ids=replicated_region_ids,
            hybrid_mla_mamba=hybrid_mla_mamba,
            group_spec_types=getattr(self, "_group_spec_types", ()),
            local_transfer_regions=getattr(self, "transfer_regions", None),
            remote_transfer_regions=getattr(nixl_agent_meta, "transfer_regions", None),
            routes=routes,
            pairings=pairings,
        )

    def _uses_semantic_region_pairing(self) -> bool:
        """Whether P/D pair regions by semantic identity (HMA or hetero wire)."""
        hetero_cfg = getattr(self, "_hetero_cfg", None)
        return bool(
            getattr(self, "_is_hma_required", False)
            or (hetero_cfg is not None and getattr(hetero_cfg, "enabled", False))
        )

    def _select_pp_regions_and_pairings(
        self,
        nixl_agent_meta: IluNixlPushAgentMetadata,
        remote_pp_rank: int,
    ) -> tuple[
        list[np.ndarray],
        list[np.ndarray],
        list[int],
        list[int],
        list[RegionPairing] | None,
        bool,
    ]:
        assert nixl_agent_meta.layer_region_ids is not None
        assert nixl_agent_meta.region_ids_by_group is not None
        dsv41 = getattr(self, "dsv41_layout", None)
        local_kv_layer_end = dsv41.kv_layer_end if dsv41 is not None else None
        allow_empty = bool(
            dsv41 is not None
            or getattr(self, "_skipped_layers", None)
            or getattr(nixl_agent_meta, "skip_layers", None)
        )
        return select_pp_regions_and_pairings(
            local_pp_split=self.pp_split,
            local_pp_rank=self.pp_rank,
            local_layer_region_ids=self.layer_region_ids,
            local_region_ids_by_group=self.region_ids_by_group,
            remote_pp_split=nixl_agent_meta.pp_split,
            remote_pp_rank=remote_pp_rank,
            remote_layer_region_ids=nixl_agent_meta.layer_region_ids,
            remote_region_ids_by_group=nixl_agent_meta.region_ids_by_group,
            is_hma_required=IluNixlPushWorkerMixin._uses_semantic_region_pairing(self),
            local_transfer_regions=self.transfer_regions,
            remote_transfer_regions=nixl_agent_meta.transfer_regions,
            include_final_stage_extra_layers=IluNixlPushWorkerMixin._mtp_enabled(self),
            local_kv_layer_end=local_kv_layer_end,
            remote_kv_layer_end=getattr(nixl_agent_meta, "kv_layer_end", None),
            allow_empty_skipped_overlap=allow_empty,
            require_glm_state=is_glm5next_config(getattr(self, "vllm_config", None)),
        )

    def _group_total_kv_heads(self, group_idx: int) -> int:
        """Resolve total KV head count across TP for attention group ``group_idx``."""
        group_spec_types = getattr(self, "_group_spec_types", ())
        if 0 <= group_idx < len(group_spec_types):
            spec_type = group_spec_types[group_idx]
            if issubclass(spec_type, (MLAAttentionSpec, SlidingWindowMLASpec)):
                return 1
            if _is_ssm_spec(spec_type):
                return 0
        kv_cfg = getattr(self, "kv_cache_config", None)
        groups = getattr(kv_cfg, "kv_cache_groups", None) or ()
        if 0 <= group_idx < len(groups):
            spec = groups[group_idx].kv_cache_spec
            if isinstance(spec, UniformTypeKVCacheSpecs) and spec.kv_cache_specs:
                spec = next(iter(spec.kv_cache_specs.values()))
            if isinstance(spec, (MLAAttentionSpec, SlidingWindowMLASpec)):
                return 1
            spec_total = getattr(spec, "total_num_kv_heads", None)
            if spec_total is not None and int(spec_total) > 0:
                return int(spec_total)
            local_heads = int(getattr(spec, "num_kv_heads", 0) or 0)
            if local_heads > 1:
                # Multiple local KV heads per TP rank implies no TP duplication.
                return local_heads * int(getattr(self, "world_size", 1) or 1)
        return int(getattr(self.transfer_topo, "total_num_kv_heads", 0) or 0)

    def _region_attention_group_idx(
        self,
        region_id: int,
        fallback_group_idx: int | None,
    ) -> int | None:
        """Return the attention group index owning ``region_id``."""
        group_spec_types = getattr(self, "_group_spec_types", ())
        region_gids = getattr(self, "region_group_ids", None)
        if region_gids is not None and 0 <= region_id < len(region_gids):
            gid = int(region_gids[region_id])
            if 0 <= gid < len(group_spec_types) and _is_attention_spec(
                group_spec_types[gid]
            ):
                return gid
        return fallback_group_idx

    def _region_rank_offset_factor(
        self,
        plan: Any,
        reg_group: int | None,
        nixl_agent_meta: IluNixlPushAgentMetadata,
    ) -> int:
        """Compute per-group head offset factor for ``P_TP > D_TP`` writes."""
        default_factor = int(getattr(plan, "rank_offset_factor", 0) or 0)
        if reg_group is None or self.transfer_topo is None:
            return default_factor
        remote_tp_size = getattr(nixl_agent_meta, "tp_size", None)
        if remote_tp_size is None:
            engine_id = getattr(nixl_agent_meta, "engine_id", None)
            get_info = getattr(self.transfer_topo, "get_engine_info", None)
            if engine_id and callable(get_info):
                with suppress(KeyError, ValueError):
                    engine_info = get_info(engine_id)
                    remote_tp_size = getattr(engine_info, "remote_tp_size", None)
        if not remote_tp_size:
            return default_factor
        tp_ratio = self.transfer_topo.tp_ratio(int(remote_tp_size))
        if tp_ratio <= 1:
            return default_factor
        group_kv_heads = self._group_total_kv_heads(reg_group)
        if group_kv_heads <= 0:
            return default_factor
        dup_stride = (
            min(tp_ratio, self.world_size // group_kv_heads)
            if self.world_size > group_kv_heads
            else 1
        )
        return (self.tp_rank % tp_ratio) // dup_stride

    def _fa_desc_group_ids(
        self, num_fa_descs: int, fallback_group_idx: int | None
    ) -> list[int | None]:
        """Map each FA descriptor index ``0..num_fa_descs-1`` to its attention group."""
        if num_fa_descs <= 0:
            return []
        xfer_indices = getattr(self, "_transfer_layer_region_indices", ())
        region_num_blocks = getattr(self, "region_num_blocks", None)
        if xfer_indices and region_num_blocks:
            region_order = list(xfer_indices)
            counts = [int(region_num_blocks[i]) for i in region_order]
        elif region_num_blocks:
            # Upstream _build_fa_local builds descriptors across all regions
            # (0..num_regions-1) including SSM placeholders when layer-name
            # routing is inactive; try full region order first.
            region_order = list(range(len(region_num_blocks)))
            counts = [int(region_num_blocks[i]) for i in region_order]
            if sum(counts) != num_fa_descs:
                ssm_set = set(getattr(self, "_ssm_region_indices", None) or ())
                region_order = [
                    i for i in range(len(region_num_blocks)) if i not in ssm_set
                ]
                counts = [int(region_num_blocks[i]) for i in region_order]
        else:
            return [fallback_group_idx] * num_fa_descs
        if sum(counts) != num_fa_descs:
            return [fallback_group_idx] * num_fa_descs
        out: list[int | None] = []
        for rid, count in zip(region_order, counts):
            gid = self._region_attention_group_idx(rid, fallback_group_idx)
            out.extend([gid] * count)
        return out

    def _remote_transfer_regions(
        self,
        engine_id: str,
        nixl_agent_meta: IluNixlPushAgentMetadata,
        selected_local_region_ids: list[int],
        selected_remote_region_ids: list[int],
    ) -> list[tuple[int, int, int]]:
        if not selected_local_region_ids:
            return []
        if (
            IluNixlPushWorkerMixin._uses_semantic_region_pairing(self)
            and not getattr(self, "_has_mamba", False)
            and (
                getattr(self, "use_mla", False)
                or all(
                    self._is_region_replicated(rid) for rid in selected_local_region_ids
                )
            )
        ):
            return [
                (region_id, nixl_agent_meta.block_lens[region_id], 0)
                for region_id in selected_remote_region_ids
            ]

        assert self.transfer_topo is not None
        fa_group_idx = _sharded_attention_group_idx(self._group_spec_types)
        plan = self.tp_mappings[engine_id]
        default_split_reads = (
            len(plan.source_ranks_per_group[fa_group_idx])
            if fa_group_idx is not None
            and fa_group_idx < len(plan.source_ranks_per_group)
            else 0
        )
        block_size_ratio = self.transfer_topo.block_size_ratio(
            nixl_agent_meta.block_size
        )

        regions: list[tuple[int, int, int]] = []
        for local_region_id, remote_region_id in zip(
            selected_local_region_ids, selected_remote_region_ids
        ):
            replicated = self._is_region_replicated(local_region_id)
            reg_group = self._region_attention_group_idx(local_region_id, fa_group_idx)
            split_reads = (
                len(plan.source_ranks_per_group[reg_group])
                if reg_group is not None
                and reg_group < len(plan.source_ranks_per_group)
                else default_split_reads
            )
            local_block_len = self.block_len_per_layer[local_region_id]
            remote_kv_block_len = local_block_len // block_size_ratio
            if block_size_ratio > 1:
                local_block_len = remote_kv_block_len

            if replicated or split_reads == 0:
                num_reads = 1
                rank_offset = 0
            else:
                num_reads = split_reads
                rank_offset = (
                    self._region_rank_offset_factor(plan, reg_group, nixl_agent_meta)
                    * remote_kv_block_len
                )
            regions.append(
                (remote_region_id, local_block_len // num_reads, rank_offset)
            )
        return regions

    def _build_mamba_local(self, base_addresses: list[int]) -> np.ndarray:
        aux_sizes = resolve_mamba_aux_sizes(self)
        if not aux_sizes:
            return super()._build_mamba_local(base_addresses)
        assert base_addresses, "Local KV cache base addresses must not be empty."
        assert self._conv_decomp is not None
        conv_offsets = self._conv_decomp.local_conv_offsets
        conv_size, ssm_size = self._mamba_ssm_size
        num_blocks = self._logical_num_blocks
        physical_per_logical = self._physical_blocks_per_logical_kv_block
        device_id = self.device_id
        block_arange = np.arange(num_blocks, dtype=np.uint64)
        parts: list[np.ndarray] = []

        region_indices = (
            self._ssm_region_indices
            if getattr(self, "_ssm_region_indices", None) is not None
            else range(len(base_addresses))
        )
        for i in region_indices:
            base_addr = base_addresses[i]
            block_stride = self.block_stride_per_layer[i] * physical_per_logical
            blk_addrs = base_addr + block_arange * block_stride
            for off, sz in conv_offsets:
                parts.append(self._stack_descs(blk_addrs + off, sz, device_id))
            parts.append(self._stack_descs(blk_addrs + conv_size, ssm_size, device_id))
            aux_off = conv_size + ssm_size
            for aux_sz in aux_sizes:
                parts.append(self._stack_descs(blk_addrs + aux_off, aux_sz, device_id))
                aux_off += aux_sz

        if (region_index := self._ple_region_index) is not None:
            block_len = self.block_len_per_layer[region_index] * physical_per_logical
            block_stride = (
                self.block_stride_per_layer[region_index] * physical_per_logical
            )
            block_addrs = base_addresses[region_index] + block_arange * block_stride
            parts.append(self._stack_descs(block_addrs, block_len, self.device_id))

        return np.concatenate(parts) if parts else np.empty((0, 3), dtype=np.uint64)

    def _build_local_splits_from_plan(
        self,
        plan: Any,
        src_blocks_data: np.ndarray,
        num_fa_descs: int,
        block_size_ratio: int = 1,
    ):
        aux_sizes = resolve_mamba_aux_sizes(self)
        attn_groups = [
            i for i, t in enumerate(self._group_spec_types) if _is_attention_spec(t)
        ]
        first_attn_idx = attn_groups[0] if attn_groups else None
        fa_idx = _sharded_attention_group_idx(self._group_spec_types)
        fa_ranks = (
            plan.source_ranks_per_group[fa_idx]
            if fa_idx is not None and fa_idx < len(plan.source_ranks_per_group)
            else ()
        )
        fa_num_splits = len(fa_ranks)
        num_targets = len(plan.all_source_ranks)
        uniform_attn_splits = (
            len(
                {
                    tuple(plan.source_ranks_per_group[g])
                    for g in attn_groups
                    if g < len(plan.source_ranks_per_group)
                }
            )
            <= 1
        )
        if (
            not aux_sizes
            and uniform_attn_splits
            and fa_idx is not None
            and fa_idx == first_attn_idx
            and fa_num_splits == num_targets
            and fa_num_splits > 0
        ):
            yield from super()._build_local_splits_from_plan(
                plan, src_blocks_data, num_fa_descs, block_size_ratio
            )
            return
        has_ssm_descs = num_fa_descs < len(src_blocks_data)
        ssm_idx = next(
            (i for i, t in enumerate(self._group_spec_types) if _is_ssm_spec(t)),
            None,
        )
        ssm_num_splits = (
            len(plan.source_ranks_per_group[ssm_idx])
            if has_ssm_descs and ssm_idx is not None
            else 0
        )
        fa_desc_replicated = self._fa_desc_replicated(num_fa_descs)
        fa_desc_groups = self._fa_desc_group_ids(num_fa_descs, fa_idx)
        sharded_desc_end = len(src_blocks_data) - (
            self._logical_num_blocks if self._ple_region_index is not None else 0
        )
        assert num_fa_descs <= sharded_desc_end
        if num_fa_descs < sharded_desc_end:
            assert ssm_num_splits > 0, (
                "Non-FA sharded descriptors require at least one SSM target rank"
            )
        max_fa_splits = max(
            (
                len(plan.source_ranks_per_group[g])
                for g in set(fa_desc_groups)
                if g is not None and g < len(plan.source_ranks_per_group)
            ),
            default=fa_num_splits,
        )
        assert block_size_ratio == 1 or max_fa_splits <= 1 or all(fa_desc_replicated), (
            "Head-sharded attention reads with P_TP > D_TP and heterogeneous "
            "block sizes are not supported"
        )

        num_sharded_sub = 0
        total_ssm_sub = 0
        num_logical = getattr(self, "_logical_num_blocks", 0)
        if aux_sizes and num_fa_descs < sharded_desc_end:
            assert self._conv_decomp is not None
            num_sharded_sub = len(self._conv_decomp.local_conv_offsets) + 1
            total_ssm_sub = num_sharded_sub + len(aux_sizes)
        src_blocks_list = src_blocks_data.tolist()
        group_rank_maps: dict[int | None, tuple[int, dict[int, int]]] = {}
        for g in set(fa_desc_groups) | {fa_idx}:
            ranks = (
                plan.source_ranks_per_group[g]
                if g is not None and g < len(plan.source_ranks_per_group)
                else ()
            )
            group_rank_maps[g] = (len(ranks), {r: slot for slot, r in enumerate(ranks)})

        for p_idx, p_rank in enumerate(plan.all_source_ranks):
            slot_by_group: dict[int | None, tuple[int, int]] = {}
            for g, (g_splits, rank_to_slot) in group_rank_maps.items():
                if g_splits == 0:
                    g_slot = 0
                elif p_rank in rank_to_slot:
                    g_slot = rank_to_slot[p_rank]
                else:
                    g_slot = (p_idx * g_splits) // num_targets
                slot_by_group[g] = (g_splits, g_slot)
            handle: list[tuple[int, int, int]] = []
            for j, (addr, local_len, dev) in enumerate(src_blocks_list):
                if j < num_fa_descs:
                    g_splits, g_slot = slot_by_group[fa_desc_groups[j]]
                    if fa_desc_replicated[j] or g_splits == 0:
                        handle.append((addr, local_len, dev))
                    else:
                        chunk = local_len // g_splits
                        handle.append((addr + g_slot * chunk, chunk, dev))
                elif j < sharded_desc_end:
                    if total_ssm_sub > 0:
                        ssm_sub = ((j - num_fa_descs) // num_logical) % total_ssm_sub
                        if ssm_sub < num_sharded_sub:
                            chunk = local_len // ssm_num_splits
                            handle.append((addr + p_idx * chunk, chunk, dev))
                        else:
                            # Trailing MambaSpec states (e.g. PLE window, QSA carry)
                            # are TP-replicated and transfer in full.
                            handle.append((addr, local_len, dev))
                    else:
                        chunk = local_len // ssm_num_splits
                        handle.append((addr + p_idx * chunk, chunk, dev))
                else:
                    handle.append((addr, local_len, dev))
            yield handle

    def _build_pp_mamba_remote(
        self,
        nixl_agent_meta: IluNixlPushAgentMetadata,
        selected_remote_region_ids: list[int],
        remote_tp_size: int,
    ) -> np.ndarray:
        if not selected_remote_region_ids:
            return np.empty((0, 3), dtype=np.uint64)
        assert self.transfer_topo is not None and self._conv_decomp is not None
        local_aux_sizes = resolve_mamba_aux_sizes(self)
        remote_aux_sizes = tuple(
            int(x) for x in (getattr(nixl_agent_meta, "mamba_aux_sizes", None) or ())
        )
        if local_aux_sizes != remote_aux_sizes:
            raise ValueError(
                "Incompatible Push auxiliary Mamba state layout: "
                f"local mamba_aux_sizes={local_aux_sizes}, "
                f"remote mamba_aux_sizes={remote_aux_sizes}."
            )
        local_conv_bytes = self._mamba_ssm_size[0]
        remote_conv_bytes = nixl_agent_meta.ssm_sizes[0]
        if local_conv_bytes * self.world_size != remote_conv_bytes * remote_tp_size:
            raise ValueError(
                f"Incompatible Push conv state: local {local_conv_bytes} bytes "
                f"per TP rank at TP={self.world_size}, remote {remote_conv_bytes} "
                f"bytes per TP rank at TP={remote_tp_size}. Both endpoints must "
                "use the same conv history per channel and state dtype."
            )
        tp_ratio = self.transfer_topo.tp_ratio(remote_tp_size)
        local_offset = self.tp_rank % max(tp_ratio, 1)
        skip_aux = tp_ratio > 1 and local_offset != 0
        conv_offsets = self._conv_decomp.remote_conv_offsets(local_offset, tp_ratio)
        ssm_size = (
            self._mamba_ssm_size[1] if tp_ratio >= 1 else nixl_agent_meta.ssm_sizes[1]
        )
        remote_ratio = nixl_agent_meta.physical_blocks_per_logical_kv_block
        num_blocks = nixl_agent_meta.num_blocks // remote_ratio
        block_arange = np.arange(num_blocks, dtype=np.uint64)
        block_strides = nixl_agent_meta.block_strides or nixl_agent_meta.block_lens
        virtual_packed = metadata_uses_virtual_packed_regions(nixl_agent_meta)
        remote_regions = regions_by_id(nixl_agent_meta.transfer_regions)
        parts: list[np.ndarray] = []

        for region_id in selected_remote_region_ids:
            region = remote_regions.get(region_id)
            if virtual_packed and region is not None:
                base_addr = (
                    nixl_agent_meta.kv_caches_base_addr[region.physical_backing_id]
                    + region.byte_offset
                )
                page_stride = region.block_stride * remote_ratio
            else:
                base_addr = nixl_agent_meta.kv_caches_base_addr[region_id]
                page_stride = block_strides[region_id] * remote_ratio
            block_addrs = base_addr + block_arange * page_stride
            for offset, size in conv_offsets:
                parts.append(
                    self._stack_descs(
                        block_addrs + offset, size, nixl_agent_meta.device_id
                    )
                )
            ssm_addrs = (
                block_addrs + nixl_agent_meta.ssm_sizes[0] + local_offset * ssm_size
            )
            parts.append(
                self._stack_descs(ssm_addrs, ssm_size, nixl_agent_meta.device_id)
            )
            if not skip_aux:
                aux_off = nixl_agent_meta.ssm_sizes[0] + nixl_agent_meta.ssm_sizes[1]
                for aux_sz in local_aux_sizes:
                    parts.append(
                        self._stack_descs(
                            block_addrs + aux_off, aux_sz, nixl_agent_meta.device_id
                        )
                    )
                    aux_off += aux_sz
        return np.concatenate(parts) if parts else np.empty((0, 3), dtype=np.uint64)

    def _register_pp_remote_xfer_handle(
        self,
        engine_id: str,
        remote_key: int,
        remote_agent_name: str,
        nixl_agent_meta: IluNixlPushAgentMetadata,
        selected_local_region_ids: list[int],
        selected_remote_region_ids: list[int],
        selected_ssm_remote_region_ids: list[int] | None = None,
    ) -> None:
        blocks_data: list[tuple[int, int, int]] = []
        remote_regions = regions_by_id(nixl_agent_meta.transfer_regions)
        virtual_packed = metadata_uses_virtual_packed_regions(nixl_agent_meta)
        block_strides = (
            getattr(nixl_agent_meta, "block_strides", None)
            or nixl_agent_meta.block_lens
        )
        remote_region_counts: list[int] = []
        for region_id, transfer_len, rank_offset in self._remote_transfer_regions(
            engine_id,
            nixl_agent_meta,
            selected_local_region_ids,
            selected_remote_region_ids,
        ):
            region = remote_regions.get(region_id)
            region_blocks = (
                int(region.num_blocks)
                if region is not None and region.num_blocks > 0
                else (
                    int(nixl_agent_meta.region_num_blocks[region_id])
                    if getattr(nixl_agent_meta, "region_num_blocks", None)
                    and region_id < len(nixl_agent_meta.region_num_blocks)
                    else int(nixl_agent_meta.num_blocks)
                )
            )
            remote_region_counts.append(region_blocks)
            if virtual_packed:
                if region is None:
                    raise RuntimeError(
                        "Packed remote descriptor is missing transfer-region "
                        f"metadata for region {region_id}"
                    )
                if transfer_len + rank_offset > region.block_len:
                    raise RuntimeError(
                        "Packed remote TP slice exceeds its semantic slot for "
                        f"region {region_id}: offset={rank_offset}, "
                        f"length={transfer_len}, page_size={region.block_len}"
                    )
                physical_base = nixl_agent_meta.kv_caches_base_addr[
                    region.physical_backing_id
                ]
                slot_base = physical_base + region.byte_offset
                page_stride = region.block_stride
            elif getattr(nixl_agent_meta, "packed_block_stride", 0) > 0:
                slot_base = nixl_agent_meta.kv_caches_base_addr[region_id]
                page_stride = nixl_agent_meta.packed_block_stride
            else:
                slot_base = nixl_agent_meta.kv_caches_base_addr[region_id]
                page_stride = block_strides[region_id]
            for block_id in range(region_blocks):
                blocks_data.append(
                    (
                        slot_base + block_id * page_stride + rank_offset,
                        transfer_len,
                        nixl_agent_meta.device_id,
                    )
                )

        if not hasattr(self, "_remote_desc_cumsum"):
            self._remote_desc_cumsum = {}
        self._remote_desc_cumsum.setdefault(engine_id, {})[remote_key] = (
            exclusive_cumsum(remote_region_counts)
        )
        if not hasattr(self, "_remote_fa_num_regions"):
            self._remote_fa_num_regions = {}
        self._remote_fa_num_regions.setdefault(engine_id, {})[remote_key] = len(
            selected_remote_region_ids
        )

        if getattr(self, "_has_mamba", False):
            ssm_remote_ids = selected_ssm_remote_region_ids
            if ssm_remote_ids is None:
                ssm_remote_ids = (
                    getattr(self, "_selected_ssm_remote_region_ids", {})
                    .get(engine_id, {})
                    .get(remote_key)
                )
            if ssm_remote_ids is None:
                ssm_remote_ids = selected_remote_region_ids
            fa_blocks = (
                np.asarray(blocks_data, dtype=np.uint64)
                if blocks_data
                else np.empty((0, 3), dtype=np.uint64)
            )
            remote_tp_size = self.transfer_topo.get_engine_info(
                engine_id
            ).remote_tp_size
            blocks_data = np.concatenate(
                [
                    fa_blocks,
                    IluNixlPushWorkerMixin._build_pp_mamba_remote(
                        self,
                        nixl_agent_meta,
                        ssm_remote_ids,
                        remote_tp_size,
                    ),
                ]
            )

        if len(blocks_data) == 0:
            self.dst_xfer_side_handles[engine_id][remote_key] = None
            return
        mem_type = getattr(nixl_agent_meta, "kv_buffer_memory_type", None) or "VRAM"
        descs = self.nixl_wrapper.get_xfer_descs(blocks_data, mem_type)
        self.dst_xfer_side_handles[engine_id][remote_key] = (
            self.nixl_wrapper.prep_xfer_dlist(remote_agent_name, descs)
        )

    def _needs_split_local_xfer_handles(self, tp_ratio: int, plan) -> bool:
        return tp_ratio < 0 and (
            not getattr(self, "use_mla", False)
            or len(getattr(plan, "all_source_ranks", ())) > 1
        )

    def _ensure_pp_local_split_handles(
        self, engine_id: str, remote_tp_size: int
    ) -> None:
        assert self.transfer_topo is not None
        tp_ratio = self.transfer_topo.tp_ratio(remote_tp_size)
        plan = self.tp_mappings[engine_id]
        remote_info = self.transfer_topo.get_engine_info(engine_id)
        remote_block_size = remote_info.remote_block_size
        split_key = (tp_ratio, remote_block_size)
        if (
            not IluNixlPushWorkerMixin._needs_split_local_xfer_handles(
                self, tp_ratio, plan
            )
            or split_key in self.src_xfer_handles_by_tp_ratio
        ):
            return

        block_size_ratio = self.transfer_topo.block_size_ratio(remote_block_size)
        src_blocks_data = self.src_blocks_data
        if block_size_ratio > 1:
            if remote_block_size not in self.src_xfer_handles_by_block_size:
                handle, blocks_data = self.register_local_xfer_handler(
                    remote_block_size
                )
                self.src_xfer_handles_by_block_size[remote_block_size] = handle
                self.src_blocks_data_by_block_size[remote_block_size] = blocks_data
            src_blocks_data = self.src_blocks_data_by_block_size[remote_block_size]

        self.src_xfer_handles_by_tp_ratio[split_key] = []
        for handle_data in self._build_local_splits_from_plan(
            plan,
            src_blocks_data,
            self.num_descs * block_size_ratio,
            block_size_ratio,
        ):
            local_descs = self.nixl_wrapper.get_xfer_descs(
                handle_data, self.nixl_memory_type
            )
            self.src_xfer_handles_by_tp_ratio[split_key].append(
                self.nixl_wrapper.prep_xfer_dlist("NIXL_INIT_AGENT", local_descs)
            )

    def _compile_and_cache_xfer_plan(
        self,
        engine_id: str,
        remote_key: int,
        block_size_ratio: int,
    ) -> CompiledXferPlan:
        remote_info = self.transfer_topo.get_engine_info(engine_id)
        routes = (
            getattr(self, "_mamba_hma_routes", {}).get(engine_id, {}).get(remote_key)
        )
        pairings = (
            getattr(self, "region_pairings", {}).get(engine_id, {}).get(remote_key)
        )
        local_groups = (
            getattr(self, "local_region_ids_by_group", {})
            .get(engine_id, {})
            .get(remote_key)
        )
        remote_groups = (
            getattr(self, "remote_region_ids_by_group", {})
            .get(engine_id, {})
            .get(remote_key)
        )
        num_remote_fa = (
            getattr(self, "_remote_fa_num_regions", {})
            .get(engine_id, {})
            .get(remote_key)
        )
        xfer_indices = getattr(self, "_transfer_layer_region_indices", ())
        tp_ratio = self.transfer_topo.tp_ratio(remote_info.remote_tp_size)
        skip_mamba_aux = tp_ratio > 1 and (self.tp_rank % tp_ratio != 0)
        compiled = compile_xfer_plan(
            local_num_blocks=self.dst_num_blocks[self.engine_id],
            remote_num_blocks=self.dst_num_blocks[engine_id],
            local_physical_per_logical=self._physical_blocks_per_logical_kv_block,
            remote_physical_per_logical=remote_info.remote_physical_blocks_per_logical,
            block_size_ratio=block_size_ratio,
            num_local_fa_regions=(
                len(xfer_indices)
                if xfer_indices
                else int(getattr(self, "num_regions", 0))
            ),
            num_remote_fa_regions=num_remote_fa,
            group_spec_types=getattr(self, "_group_spec_types", ()),
            conv_decomp=getattr(self, "_conv_decomp", None),
            local_cumsum=getattr(self, "_local_desc_cumsum", None),
            remote_cumsum=getattr(self, "_remote_desc_cumsum", {})
            .get(engine_id, {})
            .get(remote_key),
            wire_desc_offsets=(
                getattr(self, "_region_desc_offsets", ())
                if getattr(self, "_wire_plan", None) is not None
                else ()
            ),
            local_region_page_ratios=(
                getattr(self, "_region_page_ratios", ())
                if getattr(self, "_wire_plan", None) is not None
                else ()
            ),
            routes=routes,
            pairings=pairings,
            local_region_ids_by_group=local_groups,
            remote_region_ids_by_group=remote_groups,
            num_mamba_aux_states=len(resolve_mamba_aux_sizes(self)),
            skip_mamba_aux=skip_mamba_aux,
        )
        if not hasattr(self, "_compiled_xfer_plans"):
            self._compiled_xfer_plans = {}
        self._compiled_xfer_plans.setdefault(engine_id, {})[remote_key] = compiled
        return compiled

    def _plan_mamba_peer_regions(
        self,
        nixl_agent_meta: IluNixlPushAgentMetadata,
        remote_pp_rank: int,
        remote_tp_size: int,
    ) -> tuple[list[HmaTransferRoute], list[int], list[int], list[int]]:
        """Select and validate this peer's logical routes before installing native handles."""
        local_sets = parse_pp_stage_layer_sets(self.pp_split)
        remote_sets = parse_pp_stage_layer_sets(nixl_agent_meta.pp_split)
        local_total = pp_total_layers(self.pp_split)
        remote_total = pp_total_layers(nixl_agent_meta.pp_split)
        local_layers = local_sets[self.pp_rank]
        remote_layers = remote_sets[remote_pp_rank]
        overlap_layers = local_layers & remote_layers
        both_last_stage = (
            self.pp_rank == len(local_sets) - 1
            and remote_pp_rank == len(remote_sets) - 1
        )
        has_mtp_overlap = bool(
            both_last_stage
            and IluNixlPushWorkerMixin._mtp_enabled(self)
            and self.layer_region_ids
            and nixl_agent_meta.layer_region_ids
            and any(
                is_mtp_layer_name(ln, target_total_layers=local_total)
                for ln in self.layer_region_ids
            )
            and any(
                is_mtp_layer_name(ln, target_total_layers=remote_total)
                for ln in nixl_agent_meta.layer_region_ids
            )
        )
        if not overlap_layers and not has_mtp_overlap:
            raise RuntimeError(
                "Heterogeneous PP handshake selected a remote PP stage "
                "with no overlapping layers: "
                f"local={sorted(local_layers)[:8]}, "
                f"remote={sorted(remote_layers)[:8]}."
            )
        raw_selected_local = region_ids_for_layer_set(
            self.layer_region_ids,
            overlap_layers,
            target_total_layers=local_total,
        )
        raw_selected_remote = region_ids_for_layer_set(
            nixl_agent_meta.layer_region_ids,
            overlap_layers,
            target_total_layers=remote_total,
        )
        extra_overlap = False
        if IluNixlPushWorkerMixin._mtp_enabled(self) and both_last_stage:
            local_extra = region_ids_for_mtp_layers(self.layer_region_ids, local_total)
            remote_extra = region_ids_for_mtp_layers(
                nixl_agent_meta.layer_region_ids, remote_total
            )
            if local_extra and remote_extra:
                extra_overlap = True
                raw_selected_local.extend(
                    r for r in local_extra if r not in raw_selected_local
                )
                raw_selected_remote.extend(
                    r for r in remote_extra if r not in raw_selected_remote
                )
        assert nixl_agent_meta.transfer_regions is not None
        require_glm_state = is_glm5next_config(getattr(self, "vllm_config", None))
        num_groups = len(self.region_ids_by_group)
        plan = build_mamba_hma_transfer_routes(
            raw_selected_local,
            raw_selected_remote,
            self.transfer_regions,
            nixl_agent_meta.transfer_regions,
            require_glm_state=require_glm_state,
            num_local_groups=num_groups,
            group_spec_types=getattr(self, "_group_spec_types", None),
            ssm_region_indices=getattr(self, "_ssm_region_indices", None),
            overlap_layers=overlap_layers,
            allow_mtp_extra=extra_overlap,
            mtp_target_total_layers=(
                min(local_total, remote_total) if extra_overlap else None
            ),
        )
        if require_glm_state:
            by_id = regions_by_id(nixl_agent_meta.transfer_regions)
            _, _, _, remote_ssm_regions = plan
            for region_id in remote_ssm_regions:
                for layout in (by_id[region_id].state_layouts or {}).values():
                    if layout.kind == "qkv_ds_recurrent":
                        segments = layout.kda_segments(remote_tp_size)
                        if tuple(nixl_agent_meta.ssm_sizes) != segments[-1]:
                            raise ValueError(
                                "Remote KDA descriptor offsets differ from state layout"
                            )
        return plan

    def _preflight_glm_peer_regions(self, metadata, pp_rank, tp_size):
        """Validate logical owners and descriptor geometry without installing a peer."""
        if self._is_hma_required and self._has_mamba:
            routes, _, remote_ids, _ = self._plan_mamba_peer_regions(
                metadata, pp_rank, tp_size
            )
            self._validate_pp_hma_region_lengths(
                metadata, [], [], remote_ids, remote_tp_size=tp_size, routes=routes
            )
            return
        local_groups, remote_groups, local_ids, remote_ids, pairings, inactive = (
            self._select_pp_regions_and_pairings(metadata, pp_rank)
        )
        if inactive:
            return
        if IluNixlPushWorkerMixin._uses_semantic_region_pairing(self):
            self._validate_pp_hma_region_lengths(
                metadata,
                local_groups,
                remote_groups,
                remote_ids,
                remote_tp_size=tp_size,
                pairings=pairings,
            )
        else:
            self._validate_pp_selected_region_lengths(
                metadata,
                local_ids,
                remote_ids,
                tp_size,
                remote_kv_replicated=tp_size > self.transfer_topo.total_num_kv_heads,
            )

    def add_remote_agent(
        self,
        nixl_agent_meta: IluNixlPushAgentMetadata,
        remote_tp_rank: int = 0,
        remote_tp_size: int = 1,
        remote_pp_rank: int = 0,
        remote_pp_size: int = 1,
        on_native_peer: Callable[[str], None] | None = None,
    ) -> str:
        if (
            nixl_agent_meta.layer_region_ids is None
            or nixl_agent_meta.region_ids_by_group is None
        ):
            raise RuntimeError(
                "Heterogeneous PP requires layer_region_ids and "
                "region_ids_by_group in the "
                "IluNixlPush handshake metadata."
            )
        if (
            IluNixlPushWorkerMixin._uses_semantic_region_pairing(self)
            and nixl_agent_meta.transfer_regions is None
        ):
            raise RuntimeError(
                "Heterogeneous PP with HMA requires transfer_regions in the "
                "IluNixlPush handshake metadata."
            )

        engine_id = nixl_agent_meta.engine_id
        host_staging = getattr(self, "_host_staging_producer", False)
        hetero_enabled = bool(
            getattr(getattr(self, "_hetero_cfg", None), "enabled", False)
        )
        local_layout = getattr(self, "dsv41_layout", None)
        local_main_fmt, local_idx_layout = resolve_wire_format_tags(
            local_layout,
            host_staging_producer=host_staging,
            hetero_enabled=hetero_enabled,
            vllm_config=getattr(self, "vllm_config", None),
        )
        validate_dsv41_peer_handshake(
            wire_dsv41_layout(
                local_layout,
                host_staging_producer=host_staging,
                hetero_enabled=hetero_enabled,
            ),
            remote_engine_id=engine_id,
            remote_swa_bounded_replay=getattr(
                nixl_agent_meta, "swa_bounded_replay", None
            ),
            remote_kv_source_layers=getattr(nixl_agent_meta, "kv_source_layers", None),
            remote_index_source_layers=getattr(
                nixl_agent_meta, "index_source_layers", None
            ),
            remote_compress_ratios=getattr(nixl_agent_meta, "compress_ratios", None),
            remote_main_kv_format=getattr(nixl_agent_meta, "main_kv_format", "none"),
            remote_indexer_kv_layout=getattr(
                nixl_agent_meta, "indexer_kv_layout", "legacy"
            ),
            local_main_kv_format=local_main_fmt,
            local_indexer_kv_layout=local_idx_layout,
            vllm_config=getattr(self, "vllm_config", None),
        )

        remote_key = remote_pp_rank * remote_tp_size + remote_tp_rank
        if remote_key in self._remote_agents.get(engine_id, {}):
            return self._remote_agents[engine_id][remote_key]

        assert self.transfer_topo is not None
        physical_blocks_per_logical = (
            nixl_agent_meta.physical_blocks_per_logical_kv_block
        )
        remote_dcp_size = getattr(nixl_agent_meta, "dcp_size", 1)
        remote_first_len = (
            nixl_agent_meta.block_lens[0]
            if nixl_agent_meta.block_lens
            else (self.block_len_per_layer[0] if self.block_len_per_layer else 0)
        )
        transfer_info = EngineTransferInfo(
            remote_tp_size=remote_tp_size,
            remote_block_size=nixl_agent_meta.block_size,
            remote_block_len=remote_first_len,
            remote_physical_blocks_per_logical=physical_blocks_per_logical,
            remote_dcp_size=remote_dcp_size,
        )
        self.transfer_topo.register_remote_engine(engine_id, transfer_info)
        self.tp_mappings[engine_id] = compute_tp_mapping(
            transfer_topology=self.transfer_topo,
            remote_tp_size=remote_tp_size,
            group_spec_types=self._group_spec_types,
            remote_dcp_size=remote_dcp_size,
        )
        self._remote_pp_size_by_engine[engine_id] = remote_pp_size
        self._remote_pp_split_by_engine[engine_id] = nixl_agent_meta.pp_split
        if not hasattr(self, "_remote_kv_layer_end_by_engine"):
            self._remote_kv_layer_end_by_engine = {}
        self._remote_kv_layer_end_by_engine[engine_id] = getattr(
            nixl_agent_meta, "kv_layer_end", None
        )
        if not hasattr(self, "_remote_supports_block_starts"):
            self._remote_supports_block_starts = {}
        self._remote_supports_block_starts[engine_id] = bool(
            getattr(nixl_agent_meta, "supports_remote_block_starts", False)
        )
        if not hasattr(self, "_remote_group_is_ssm_by_engine"):
            self._remote_group_is_ssm_by_engine = {}
        self._remote_group_is_ssm_by_engine[engine_id] = getattr(
            nixl_agent_meta, "group_is_ssm", None
        )

        if getattr(self, "_empty_producer_rank", False):
            if not hasattr(self, "_inactive_remote_keys"):
                self._inactive_remote_keys = {}
            self._inactive_remote_keys.setdefault(engine_id, set()).add(remote_key)
            num_groups = len(self.region_ids_by_group)
            empty_groups = [np.asarray([], dtype=np.int64) for _ in range(num_groups)]
            self.local_region_ids_by_group.setdefault(engine_id, {})[remote_key] = (
                empty_groups
            )
            self.remote_region_ids_by_group.setdefault(engine_id, {})[remote_key] = (
                empty_groups
            )
            if engine_id not in self.dst_num_blocks:
                self.dst_num_blocks[engine_id] = nixl_agent_meta.num_blocks
            return self.nixl_wrapper.add_remote_agent(nixl_agent_meta.agent_metadata)

        routes: list[HmaTransferRoute] | None = None
        pairings: list[RegionPairing] | None = None
        is_inactive_overlap = False
        selected_ssm_remote_ids: list[int] | None = None

        if self._is_hma_required and getattr(self, "_has_mamba", False):
            num_groups = len(self.region_ids_by_group)
            (
                routes,
                selected_local_region_ids,
                selected_remote_region_ids,
                selected_ssm_remote_ids,
            ) = IluNixlPushWorkerMixin._plan_mamba_peer_regions(
                self, nixl_agent_meta, remote_pp_rank, remote_tp_size
            )
            local_by_group: list[list[int]] = [[] for _ in range(num_groups)]
            remote_by_group: list[list[int]] = [[] for _ in range(num_groups)]
            for route in routes:
                if route.local_group_idx < num_groups:
                    for rid in route.local_desc_region_ids.tolist():
                        if rid not in local_by_group[route.local_group_idx]:
                            local_by_group[route.local_group_idx].append(rid)
                    for rid in route.remote_desc_region_ids.tolist():
                        if rid not in remote_by_group[route.local_group_idx]:
                            remote_by_group[route.local_group_idx].append(rid)
            local_region_ids_by_group = [
                np.asarray(g, dtype=np.int64) for g in local_by_group
            ]
            remote_region_ids_by_group = [
                np.asarray(g, dtype=np.int64) for g in remote_by_group
            ]
            if not hasattr(self, "_mamba_hma_routes"):
                self._mamba_hma_routes = {}
            if not hasattr(self, "_remote_fa_num_regions"):
                self._remote_fa_num_regions = {}
            if not hasattr(self, "_selected_ssm_remote_region_ids"):
                self._selected_ssm_remote_region_ids = {}
            self._mamba_hma_routes.setdefault(engine_id, {})[remote_key] = routes
            self._remote_fa_num_regions.setdefault(engine_id, {})[remote_key] = len(
                selected_remote_region_ids
            )
            self._selected_ssm_remote_region_ids.setdefault(engine_id, {})[
                remote_key
            ] = selected_ssm_remote_ids
        else:
            (
                local_region_ids_by_group,
                remote_region_ids_by_group,
                selected_local_region_ids,
                selected_remote_region_ids,
                pairings,
                is_inactive_overlap,
            ) = IluNixlPushWorkerMixin._select_pp_regions_and_pairings(
                self, nixl_agent_meta, remote_pp_rank
            )

        if engine_id not in self.dst_num_blocks:
            num_remote_regions = len(selected_remote_region_ids)
            self.dst_num_blocks[engine_id] = nixl_agent_meta.num_blocks
            self.dst_region_num_blocks[engine_id] = [
                nixl_agent_meta.num_blocks
            ] * num_remote_regions
            self.dst_region_group_ids[engine_id] = [0] * num_remote_regions
            self.dst_uses_region_group_mapping[engine_id] = False
            self.dst_region_mem_types[engine_id] = [
                getattr(nixl_agent_meta, "kv_buffer_memory_type", "VRAM")
            ] * num_remote_regions

        if is_inactive_overlap:
            if not hasattr(self, "_inactive_remote_keys"):
                self._inactive_remote_keys = {}
            self._inactive_remote_keys.setdefault(engine_id, set()).add(remote_key)
            if pairings is not None:
                if not hasattr(self, "region_pairings"):
                    self.region_pairings = {}
                self.region_pairings.setdefault(engine_id, {})[remote_key] = []
            self.local_region_ids_by_group.setdefault(engine_id, {})[remote_key] = (
                local_region_ids_by_group
            )
            self.remote_region_ids_by_group.setdefault(engine_id, {})[remote_key] = (
                remote_region_ids_by_group
            )
            return self.nixl_wrapper.add_remote_agent(nixl_agent_meta.agent_metadata)

        validate_remote_num_blocks(
            self.dst_num_blocks.get(engine_id), nixl_agent_meta.num_blocks
        )
        if IluNixlPushWorkerMixin._uses_semantic_region_pairing(self):
            self._validate_pp_hma_region_lengths(
                nixl_agent_meta,
                local_region_ids_by_group,
                remote_region_ids_by_group,
                selected_remote_region_ids,
                remote_tp_size=remote_tp_size,
                routes=routes,
                pairings=pairings,
            )
        else:
            self._validate_pp_selected_region_lengths(
                nixl_agent_meta,
                selected_local_region_ids,
                selected_remote_region_ids,
                remote_tp_size,
            )

        if pairings is not None:
            if not hasattr(self, "region_pairings"):
                self.region_pairings = {}
            self.region_pairings.setdefault(engine_id, {})[remote_key] = pairings
        self.local_region_ids_by_group.setdefault(engine_id, {})[remote_key] = (
            local_region_ids_by_group
        )
        self.remote_region_ids_by_group.setdefault(engine_id, {})[remote_key] = (
            remote_region_ids_by_group
        )

        remote_agent_name = self.nixl_wrapper.add_remote_agent(
            nixl_agent_meta.agent_metadata
        )
        if on_native_peer is not None:
            on_native_peer(remote_agent_name)
        remote_virtual_packed = metadata_uses_virtual_packed_regions(nixl_agent_meta)
        if remote_virtual_packed:
            self.kv_caches_base_addr.setdefault(engine_id, {})[remote_key] = list(
                nixl_agent_meta.kv_caches_base_addr
            )
        else:
            self.kv_caches_base_addr.setdefault(engine_id, {})[remote_key] = [
                nixl_agent_meta.kv_caches_base_addr[i]
                for i in selected_remote_region_ids
            ]

        self._register_pp_remote_xfer_handle(
            engine_id,
            remote_key,
            remote_agent_name,
            nixl_agent_meta,
            selected_local_region_ids,
            selected_remote_region_ids,
            selected_ssm_remote_region_ids=selected_ssm_remote_ids,
        )
        self._ensure_pp_local_split_handles(engine_id, remote_tp_size)

        block_size_ratio = self.transfer_topo.block_size_ratio(
            nixl_agent_meta.block_size
        )
        if self.engine_id in self.dst_num_blocks:
            IluNixlPushWorkerMixin._compile_and_cache_xfer_plan(
                self, engine_id, remote_key, block_size_ratio
            )
        return remote_agent_name

    def _get_push_recv_timeout(self) -> float:
        timeout = getattr(self, "_push_registration_timeout", None)
        if timeout is not None:
            return float(timeout)
        return resolve_push_registration_timeout(
            getattr(self, "kv_transfer_config", None)
        )

    def _reap_expired_recv_reqs(self, done_recving: set[str]) -> None:
        recv_deadlines = getattr(self, "_recv_deadlines", None)
        sched_expired = getattr(self, "_scheduler_expired_recv_reqs", None)

        if isinstance(recv_deadlines, dict) and recv_deadlines:
            for req_id in done_recving:
                recv_deadlines.pop(req_id, None)
            for req_id in self._recv_failures:
                recv_deadlines.pop(req_id, None)
            for req_id in tuple(recv_deadlines):
                if req_id not in self._recving_metadata:
                    recv_deadlines.pop(req_id, None)

        expired_candidates: list[str] = []
        seen: set[str] = set()
        if isinstance(sched_expired, set) and sched_expired:
            for req_id in tuple(sched_expired):
                if req_id not in seen:
                    seen.add(req_id)
                    expired_candidates.append(req_id)
            sched_expired.clear()

        now = time.perf_counter()
        if isinstance(recv_deadlines, dict) and recv_deadlines:
            for req_id, expires in list(recv_deadlines.items()):
                if now >= expires and req_id not in seen:
                    seen.add(req_id)
                    expired_candidates.append(req_id)

        if not expired_candidates:
            return

        recv_bitsets = getattr(self, "_recv_notif_bitsets", None)
        cancel_bitsets = getattr(self, "_recv_cancel_bitsets", None)
        cancel_anon = getattr(self, "_recv_cancel_anonymous_counts_by_req", None)
        notif_counts = getattr(self, "consumer_notification_counts_by_req", None)
        pre_recvs = getattr(self, "pre_recvs", None)
        failed_pre_recvs = getattr(self, "_failed_pre_recvs", None)

        for req_id in expired_candidates:
            if isinstance(recv_deadlines, dict):
                recv_deadlines.pop(req_id, None)
            meta = self._recving_metadata.get(req_id)
            if (
                meta is None
                or req_id in done_recving
                or req_id in self._recving_transfers
            ):
                continue

            candidate_keys = [req_id]
            remote = getattr(meta, "remote", None)
            remote_req_id = (
                getattr(remote, "request_id", None) if remote is not None else None
            )
            if remote_req_id and remote_req_id != req_id:
                candidate_keys.append(remote_req_id)

            for key in candidate_keys:
                count_key = f"recv:{canonical_base_req_id(key)}"
                if isinstance(recv_bitsets, dict):
                    recv_bitsets.pop(count_key, None)
                if isinstance(cancel_bitsets, dict):
                    cancel_bitsets.pop(count_key, None)
                if isinstance(cancel_anon, dict):
                    cancel_anon.pop(count_key, None)
                if isinstance(notif_counts, dict):
                    notif_counts.pop(count_key, None)
                if isinstance(pre_recvs, set):
                    pre_recvs.discard(key)
                if isinstance(failed_pre_recvs, set):
                    failed_pre_recvs.discard(key)

            stats = getattr(self, "xfer_stats", None)
            if stats is not None and hasattr(stats, "record_kv_expired_req"):
                stats.record_kv_expired_req()
            logger.warning(
                "Push receive for request %s timed out; marking as failed_recving.",
                req_id,
            )
            self._recv_failures.add(req_id)

    def _base_push_transfer_results(self) -> KVConnectorTransferResults:
        """Push completion without pull-side KV post-processing."""
        assert self.transfer_topo is not None
        done_sending = self._get_new_notifs()
        recv_poll = self._pop_done_transfers(self._recving_transfers)
        if isinstance(recv_poll, tuple):
            done_recving, newly_failed = recv_poll
        else:
            done_recving, newly_failed = recv_poll, set()
        if newly_failed:
            self._recv_failures.update(newly_failed)

        if hasattr(self, "_replicated_pcp_done_sending"):
            done_sending.update(self._replicated_pcp_done_sending)
            self._replicated_pcp_done_sending.clear()

        while not self._failed_recv_reqs.empty():
            try:
                req_id = self._failed_recv_reqs.get_nowait()
            except queue.Empty:
                break
            self._handle_failed_transfer(
                req_id, None, self._recv_failures, record_failed_transfer=False
            )

        self._reap_expired_recv_reqs(done_recving)

        failed_recv_reqs: set[str] = set()
        if self._recv_failures:
            for req_id in tuple(self._recv_failures):
                if req_id not in self._recving_metadata:
                    self._recv_failures.remove(req_id)
                elif req_id not in self._recving_transfers:
                    self._recv_failures.remove(req_id)
                    failed_recv_reqs.add(req_id)
        done_recving.update(failed_recv_reqs)

        recv_deadlines = getattr(self, "_recv_deadlines", None)
        recv_state_lock = getattr(self, "_recv_state_lock", None)
        recving_engine_by_req = getattr(self, "_recving_engine_by_req", None)
        disconnect_failed = getattr(self, "_disconnect_failed_recv_reqs", None)
        recv_bitsets = getattr(self, "_recv_notif_bitsets", None)
        cancel_bitsets = getattr(self, "_recv_cancel_bitsets", None)
        cancel_anon = getattr(self, "_recv_cancel_anonymous_counts_by_req", None)
        notif_counts = getattr(self, "consumer_notification_counts_by_req", None)
        pre_recvs = getattr(self, "pre_recvs", None)
        failed_pre_recvs = getattr(self, "_failed_pre_recvs", None)
        aborted_recv = getattr(self, "_aborted_recv_reqs", None)
        settled_bases = getattr(self, "_settled_recv_bases", None)
        settled_now = time.perf_counter() if done_recving else 0.0
        num_kv_groups = len(
            getattr(getattr(self, "kv_cache_config", None), "kv_cache_groups", ())
        )
        direct_device_recving: set[str] = set()
        for req_id in done_recving:
            if isinstance(recv_deadlines, dict):
                recv_deadlines.pop(req_id, None)
            was_aborted_recv = isinstance(aborted_recv, set) and req_id in aborted_recv
            if was_aborted_recv:
                aborted_recv.discard(req_id)
            if isinstance(settled_bases, dict):
                settled_bases[canonical_base_req_id(req_id)] = settled_now
            if isinstance(recving_engine_by_req, dict):
                if recv_state_lock is not None:
                    with recv_state_lock:
                        recving_engine_by_req.pop(req_id, None)
                        was_disconnect_failed = (
                            isinstance(disconnect_failed, set)
                            and req_id in disconnect_failed
                        )
                        if was_disconnect_failed:
                            disconnect_failed.discard(req_id)
                else:
                    recving_engine_by_req.pop(req_id, None)
                    was_disconnect_failed = (
                        isinstance(disconnect_failed, set)
                        and req_id in disconnect_failed
                    )
                    if was_disconnect_failed:
                        disconnect_failed.discard(req_id)
            else:
                was_disconnect_failed = False
            meta = self._recving_metadata.pop(req_id, None)
            recv_meta_idx = getattr(self, "_recv_meta_index", None)
            if recv_meta_idx is not None:
                recv_meta_idx.discard(req_id)
            assert meta is not None, f"{req_id} not found in recving_metadata list"
            if req_id in failed_recv_reqs:
                self._pending_recv_notifs.pop(req_id, None)
                if was_disconnect_failed or was_aborted_recv:
                    candidate_keys = [req_id]
                    remote = getattr(meta, "remote", None)
                    remote_req_id = (
                        getattr(remote, "request_id", None)
                        if remote is not None
                        else None
                    )
                    if remote_req_id and remote_req_id != req_id:
                        candidate_keys.append(remote_req_id)
                    for key in candidate_keys:
                        count_key = f"recv:{canonical_base_req_id(key)}"
                        if isinstance(recv_bitsets, dict):
                            recv_bitsets.pop(count_key, None)
                        if isinstance(cancel_bitsets, dict):
                            cancel_bitsets.pop(count_key, None)
                        if isinstance(cancel_anon, dict):
                            cancel_anon.pop(count_key, None)
                        if isinstance(notif_counts, dict):
                            notif_counts.pop(count_key, None)
                        if isinstance(pre_recvs, set):
                            pre_recvs.discard(key)
                        if isinstance(failed_pre_recvs, set):
                            failed_pre_recvs.discard(key)
                if (
                    not was_aborted_recv
                    and not self._is_hma_required
                    and num_kv_groups <= 1
                    and meta.local_block_ids
                ):
                    self._invalid_block_ids.put(set(meta.local_block_ids[0]))
                if was_aborted_recv:
                    logger.info(
                        "Skipping KV post-processing for aborted request %s",
                        req_id,
                    )
                else:
                    logger.warning(
                        "Skipping KV post-processing for failed request %s",
                        req_id,
                    )
                continue
            self._send_pending_recv_notifs(req_id)
            if self.use_host_buffer:
                self.sync_recved_kv_to_device(req_id, meta)
            direct_device_recving.add(req_id)

        if isinstance(settled_bases, dict) and len(settled_bases) > 4096:
            cutoff = settled_now - 120.0
            pruned = {k: ts for k, ts in settled_bases.items() if ts > cutoff}
            if len(pruned) > 4096:
                for stale_k in list(pruned)[: len(pruned) - 2048]:
                    pruned.pop(stale_k, None)
            self._settled_recv_bases = pruned

        self._sync_device_after_direct_recv(direct_device_recving)
        self._reap_expired_send_leases(done_sending)
        self._cleanup_replaced_remote_engines()

        return KVConnectorTransferResults(
            finished_sending=done_sending,
            finished_recving=done_recving,
            failed_recving=failed_recv_reqs,
        )

    def get_transfer_results(self) -> KVConnectorTransferResults:
        return self._base_push_transfer_results()

    def get_finished(self) -> tuple[set[str], set[str]]:
        results = self.get_transfer_results()
        return results.finished_sending, results.finished_recving
