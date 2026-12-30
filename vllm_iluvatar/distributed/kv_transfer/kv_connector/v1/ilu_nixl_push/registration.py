# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""KV cache registration mixin for IluNixlPushConnector (vLLM 0.31.0)."""

from __future__ import annotations

import threading
from types import SimpleNamespace
from typing import Any

import msgspec
import numpy as np
import torch
from vllm.distributed.kv_transfer.kv_connector.utils import TransferTopology
from vllm.distributed.kv_transfer.kv_connector.v1.nixl.base_worker import (
    NixlBaseConnectorWorker,
)
from vllm.distributed.kv_transfer.kv_connector.v1.nixl.metadata import (
    compute_nixl_compatibility_hash,
)
from vllm.distributed.kv_transfer.kv_connector.v1.nixl.tp_mapping import (
    _is_attention_spec,
    _is_ssm_spec,
)
from vllm.logger import init_logger
from vllm.model_executor.models.utils import extract_layer_index
from vllm.utils.torch_utils import get_dtype_size
from vllm.v1.kv_cache_interface import (
    CircularBufferSpec,
    KpoolTailSpec,
    MambaSpec,
    MLAAttentionSpec,
    SlidingWindowMLASpec,
    UniformTypeKVCacheSpecs,
)

from vllm_iluvatar.models.glm5next.state_layout import encode_state_metadata

from ..ilu_nixl_common.dsv41 import (
    resolve_quantized_kv_format,
    resolve_wire_format_tags,
    wire_dsv41_layout,
)
from ..ilu_nixl_common.fp8_hetero.wire_layout import subpage_ratio_for
from ..ilu_nixl_common.memory_registration import validate_registered_allocation_alias
from ..ilu_nixl_common.pp_topology import is_mtp_layer_name
from ..ilu_nixl_common.semantic_pairing import regions_by_id
from ..ilu_nixl_common.virtual_packed_reg import (
    append_paired_scale_regions,
    build_packed_virtual_layout,
    build_region_ids_by_group,
    exclusive_cumsum,
    is_virtual_packed_layout,
    layer_specs_for_config,
    layer_to_groups,
    transfer_groups_of,
    virtual_slot_desc,
)
from ..skip_layers import get_skip_layers
from .metadata import (
    IluNixlPushAgentMetadata,
    IluNixlPushHandshakePayload,
    compute_ilu_push_compatibility_hash,
    requires_glm_or_pp_topology_compat_hash,
)

logger = init_logger(__name__)
_NIXL_LIFECYCLE_LOCK_INIT = threading.Lock()


class RegistrationMixin:
    """VRAM/DRAM KV cache registration, virtual packed layout, and host-wire pool setup."""

    @property
    def _worker_device_id(self) -> int:
        return self.device_id if self._cuda_device_id is None else self._cuda_device_id

    def _get_nixl_lifecycle_lock(self) -> threading.RLock:
        lock = getattr(self, "_nixl_lifecycle_lock", None)
        if lock is None:
            with _NIXL_LIFECYCLE_LOCK_INIT:
                lock = getattr(self, "_nixl_lifecycle_lock", None)
                if lock is None:
                    lock = threading.RLock()
                    self._nixl_lifecycle_lock = lock
        return lock

    def _stop_host_wire_on_shutdown(self) -> None:
        stager = getattr(self, "_stager", None)
        if stager is not None:
            stager.stop()
            stager.join(timeout=5.0)
            is_alive = getattr(stager, "is_alive", None)
            if callable(is_alive) and is_alive():
                logger.warning(
                    "Host wire stager did not stop before shutdown; "
                    "retaining stager and pipeline references."
                )
                return
            self._stager = None
        pipeline = getattr(self, "_pipeline", None)
        if pipeline is not None:
            pipeline.shutdown()
            self._pipeline = None

    def _wire_cache_dtype(self) -> str:
        if self._hetero_cfg.enabled:
            return self._hetero_cfg.decode_cache_dtype
        return str(self.vllm_config.cache_config.cache_dtype)

    def _advertised_block_size(self) -> int:
        if self._hetero_cfg.enabled and self._hetero_cfg.decode_block_size > 0:
            return self._hetero_cfg.decode_block_size
        if self._wire_plan is None:
            return self.block_size
        return min(int(spec.block_size) for spec in self._wire_plan.wire_specs.values())

    def _is_packed_kv_cache(self, kv_caches: dict[str, torch.Tensor]) -> bool:
        if not kv_caches or self._has_mamba or self.use_host_buffer:
            return False
        return is_virtual_packed_layout(self.kv_cache_config, kv_caches)

    def _compute_push_compat_hash(self) -> str:
        transfer_mode = getattr(self, "_TRANSFER_MODE", "push")
        hf_cfg = getattr(
            getattr(self.vllm_config, "model_config", None), "hf_config", None
        )
        is_multi_backend_or_indexer = (
            len(getattr(self, "attn_backends", ()) or ()) > 1
            or bool(getattr(hf_cfg, "index_n_heads", None))
            or getattr(hf_cfg, "model_type", None) == "glm_loop"
        )
        if (
            getattr(self, "dsv41_layout", None) is not None
            or getattr(self, "_has_mamba", False)
            or is_multi_backend_or_indexer
            or requires_glm_or_pp_topology_compat_hash(self.vllm_config)
        ):
            return compute_ilu_push_compatibility_hash(
                self.vllm_config,
                transfer_mode=transfer_mode,
                include_dsv41_format_factors=not getattr(
                    getattr(self, "_hetero_cfg", None), "enabled", False
                ),
            )
        cfg = self.vllm_config
        spec_cfg = getattr(cfg, "speculative_config", None)
        if getattr(spec_cfg, "method", None) == "dspark":
            # DSpark draft layers are decode-local and excluded from Push
            # extra-layer pairing (_mtp_enabled() is False), so omit
            # speculative_config to match a non-speculative Prefill peer.
            cfg = SimpleNamespace(
                model_config=getattr(cfg, "model_config", None),
                cache_config=getattr(cfg, "cache_config", None),
                scheduler_config=getattr(cfg, "scheduler_config", None),
                speculative_config=None,
            )
        return compute_nixl_compatibility_hash(
            cfg,
            self.backend_name,
            transfer_mode=transfer_mode,
        )

    def _new_push_transfer_topology(self) -> TransferTopology:
        return TransferTopology(
            tp_rank=getattr(self, "transfer_tp_rank", self.tp_rank),
            tp_size=getattr(self, "transfer_tp_size", self.world_size),
            block_size=self.block_size,
            engine_id=self.engine_id,
            is_mla=self.use_mla,
            total_num_kv_heads=(
                1 if self.use_mla else self.model_config.get_total_num_kv_heads()
            ),
            attn_backends=self.attn_backends,
            dcp_size=getattr(self, "dcp_size", 1),
            tensor_shape=None,
            is_mamba=self._has_mamba,
        )

    def _set_push_handshake_metadata(self) -> None:
        host_staging = getattr(self, "_host_staging_producer", False)
        hetero_enabled = bool(
            getattr(getattr(self, "_hetero_cfg", None), "enabled", False)
        )
        local_layout = getattr(self, "dsv41_layout", None)
        dsv41 = wire_dsv41_layout(
            local_layout,
            host_staging_producer=host_staging,
            hetero_enabled=hetero_enabled,
        )
        main_kv_fmt, idx_kv_layout = resolve_wire_format_tags(
            local_layout,
            host_staging_producer=host_staging,
            hetero_enabled=hetero_enabled,
            vllm_config=getattr(self, "vllm_config", None),
        )
        block_strides = getattr(self, "block_stride_per_layer", None)
        if block_strides is None:
            block_strides = self.block_len_per_layer
        group_spec_types = getattr(self, "_group_spec_types", ())
        group_is_ssm = (
            [bool(_is_ssm_spec(t)) for t in group_spec_types]
            if group_spec_types
            else None
        )
        if self.kv_transfer_config.kv_role == "kv_producer":
            from nixl._bindings import nixlRegDList

            # D only sends notifications to a pure Push producer. Publishing P's
            # memory keys here can keep its CUDA IPC allocations alive on D.
            empty = nixlRegDList(self.nixl_wrapper.nixl_mems["VRAM"], 0)
            published_metadata = self.nixl_wrapper.get_partial_agent_metadata(
                empty, inc_conn_info=True
            )
        else:
            published_metadata = self.nixl_wrapper.get_agent_metadata()
        agent_metadata = IluNixlPushAgentMetadata(
            engine_id=self.engine_id,
            agent_metadata=published_metadata,
            device_id=self.device_id,
            kv_caches_base_addr=(
                self.kv_caches_base_addr[self.engine_id][self.tp_rank]
            ),
            num_blocks=self.num_blocks,
            block_lens=list(self.block_len_per_layer),
            block_strides=list(block_strides),
            kv_cache_layout=(
                self.kv_cache_layout
                if not self.use_host_buffer
                else self.host_buffer_kv_cache_layout
            ),
            block_size=self._advertised_block_size(),
            ssm_sizes=self._mamba_ssm_size,
            attn_backend_name=self.backend_name,
            physical_blocks_per_logical_kv_block=(
                self._physical_blocks_per_logical_kv_block
            ),
            region_num_blocks=getattr(self, "region_num_blocks", None),
            region_group_ids=getattr(self, "region_group_ids", None),
            region_names=getattr(self, "region_names", None),
            region_mem_types=getattr(self, "region_mem_types", None),
            dcp_size=getattr(self, "dcp_size", 1),
            pcp_size=getattr(self, "pcp_size", 1),
            pp_split=self.pp_split,
            pp_rank=self.pp_rank,
            tp_rank=self.tp_rank,
            wire_cache_dtype=self._wire_cache_dtype(),
            kv_buffer_memory_type=self.nixl_memory_type,
            layer_region_ids=self.layer_region_ids,
            region_ids_by_group=[
                region_ids.tolist() for region_ids in self.region_ids_by_group
            ],
            transfer_regions=self.transfer_regions,
            packed_block_stride=self.packed_block_stride,
            virtual_packed=self._virtual_packed_regions,
            kv_layer_end=dsv41.kv_layer_end if dsv41 is not None else None,
            swa_bounded_replay=(
                dsv41.swa_bounded_replay if dsv41 is not None else None
            ),
            skip_layers=list(getattr(self, "_skipped_layers", ())) or None,
            kv_source_layers=(
                list(dsv41.kv_source_layers) if dsv41 is not None else None
            ),
            index_source_layers=(
                list(dsv41.index_source_layers) if dsv41 is not None else None
            ),
            compress_ratios=(
                list(dsv41.compress_ratios) if dsv41 is not None else None
            ),
            main_kv_format=main_kv_fmt,
            indexer_kv_layout=idx_kv_layout,
            supports_sequenced_registration_ack=bool(
                getattr(getattr(self, "_recovery", None), "limit", 0)
            ),
            registration_writer=not (
                getattr(self, "_empty_producer_rank", False)
                and self._is_predictable_empty_producer()
            ),
            supports_remote_block_starts=True,
            group_is_ssm=group_is_ssm,
            mamba_aux_sizes=self._resolve_mamba_aux_sizes(),
        )
        assert self.compat_hash is not None
        spec = self.vllm_config.speculative_config
        self.xfer_handshake_metadata = IluNixlPushHandshakePayload(
            mtp_depth=(
                spec.num_speculative_tokens
                if spec is not None and spec.method == "mtp"
                else 0
            ),
            compatibility_hash=self.compat_hash,
            agent_metadata_bytes=encode_state_metadata(
                self.vllm_config, msgspec.msgpack.encode(agent_metadata)
            ),
            main_kv_format=main_kv_fmt,
            indexer_kv_layout=idx_kv_layout,
        )

    def _register_empty_rank(self, original_kv_caches: dict[str, Any]) -> None:
        """Handle a PP stage where all local KV views are skipped (e.g. V4.1 SWA/forwarder)."""
        logical_num_blocks = int(getattr(self, "_logical_num_blocks", self.num_blocks))
        if self._physical_blocks_per_logical_kv_block != 1:
            self.num_blocks = logical_num_blocks
            self.block_size = int(
                getattr(self, "_scheduler_block_size", self.block_size)
            )
            self._physical_blocks_per_logical_kv_block = 1
        self._virtual_packed_regions = True
        self.packed_block_stride = 0
        transfer_cfg = getattr(self, "kv_transfer_config", None)
        self._empty_producer_rank = (
            getattr(transfer_cfg, "kv_role", None) == "kv_producer"
        )
        if original_kv_caches:
            sample = next(iter(original_kv_caches.values()))
            self.device_id = (
                0 if sample.device.type == "cpu" else max(sample.get_device(), 0)
            )
        self.layer_region_ids = {}
        self.transfer_regions = []
        self._region_is_mla = []
        self.region_ids_by_group = build_region_ids_by_group(
            self.kv_cache_config, {}, 0
        )
        self.block_len_per_layer = []
        self.block_stride_per_layer = []
        self.region_num_blocks = []
        self.region_group_ids = []
        self.region_names = []
        self.region_mem_types = []
        self.num_regions = 0
        self.num_descs = 0
        self._local_desc_cumsum = np.zeros(0, dtype=np.int64)
        self.transfer_topo = self._new_push_transfer_topology()
        self.compat_hash = self._compute_push_compat_hash()
        self.kv_caches_base_addr[self.engine_id][self.tp_rank] = []
        self.dst_num_blocks[self.engine_id] = self.num_blocks
        self.dst_region_mem_types[self.engine_id] = []
        self.device_kv_caches = original_kv_caches
        self._normalize_single_pp_split(self.layer_region_ids)
        self._set_push_handshake_metadata()
        self._start_push_writer()

    def _register_virtual_packed_kv_cache(
        self,
        kv_caches: dict[str, torch.Tensor],
        *,
        kv_cache_scales: dict[str, torch.Tensor] | None = None,
    ) -> None:
        logical_num_blocks = int(getattr(self, "_logical_num_blocks", self.num_blocks))
        if getattr(self, "_physical_blocks_per_logical_kv_block", 1) != 1:
            self.num_blocks = logical_num_blocks
            self.block_size = int(
                getattr(self, "_scheduler_block_size", self.block_size)
            )
            self._physical_blocks_per_logical_kv_block = 1

        if self.kv_cache_config.num_blocks != self.num_blocks:
            raise ValueError(
                "Packed layout and connector block counts differ: "
                f"{self.kv_cache_config.num_blocks} != {self.num_blocks}"
            )

        storage = next(iter(kv_caches.values())).untyped_storage()
        base_addr = storage.data_ptr()
        if storage.device.type == "cpu":
            backing_memory_type = "DRAM"
            device_id = 0
        else:
            backing_memory_type = self.nixl_memory_type
            device_id = storage.device.index
            if device_id is None:
                raise ValueError(
                    "Packed virtual IluNixlPush device backing has no device index"
                )
        self.nixl_memory_type = backing_memory_type
        self.device_id = device_id
        self.packed_block_stride = 0
        self._virtual_packed_regions = True

        (
            self.layer_region_ids,
            self.region_ids_by_group,
            self.transfer_regions,
            self._region_is_mla,
        ) = build_packed_virtual_layout(
            kv_caches,
            self.kv_cache_config,
            self.kv_cache_config,
            is_dsv41=getattr(self, "dsv41_layout", None) is not None,
        )

        physical_data = [(base_addr, storage.nbytes(), device_id, "")]
        base_addresses = [base_addr]
        self.region_ids_by_group = append_paired_scale_regions(
            vllm_config=self.vllm_config,
            device_id=device_id,
            kv_caches=kv_caches,
            kv_cache_scales=kv_cache_scales,
            layout_config=self.kv_cache_config,
            block_id_config=self.kv_cache_config,
            physical_data=physical_data,
            base_addresses=base_addresses,
            layer_region_ids=self.layer_region_ids,
            transfer_regions=self.transfer_regions,
            region_is_mla=self._region_is_mla,
        )

        self.block_len_per_layer = [
            region.block_len for region in self.transfer_regions
        ]
        self.block_stride_per_layer = [
            region.block_stride for region in self.transfer_regions
        ]
        self.region_num_blocks = [
            region.num_blocks or self.num_blocks for region in self.transfer_regions
        ]
        self.region_group_ids = [
            region.group_ids[0] if len(region.group_ids) == 1 else -1
            for region in self.transfer_regions
        ]
        self.region_names = [
            region.shared_by[0] if region.shared_by else f"region_{region.region_id}"
            for region in self.transfer_regions
        ]
        self.num_regions = len(self.transfer_regions)
        self.num_descs = sum(self.region_num_blocks)
        self._local_desc_cumsum = exclusive_cumsum(self.region_num_blocks)
        group_specs = getattr(self, "_group_spec_types", ()) or ()
        self._ssm_region_indices = [
            int(region.region_id)
            for region in self.transfer_regions
            if any(
                0 <= int(gid) < len(group_specs) and _is_ssm_spec(group_specs[int(gid)])
                for gid in getattr(region, "group_ids", ()) or ()
            )
        ]
        if getattr(self, "_has_mamba", False) and not self._ssm_region_indices:
            raise RuntimeError(
                "Packed virtual IluNixlPush registration left "
                "_ssm_region_indices empty; local Mamba descriptors need "
                "every hybrid SSM region"
            )
        self.region_mem_types = [backing_memory_type] * self.num_regions
        self._uses_region_group_mapping = len(set(self.region_group_ids)) > 1
        self._mixed_mem_types = False

        self.transfer_topo = self._new_push_transfer_topology()
        self.compat_hash = self._compute_push_compat_hash()

        descs = self.nixl_wrapper.get_reg_descs(physical_data, backing_memory_type)
        self.nixl_wrapper.register_memory(descs, backends=self.nixl_backends)
        self._registered_descs.append(descs)
        self.kv_caches_base_addr[self.engine_id][self.tp_rank] = base_addresses
        self.dst_num_blocks[self.engine_id] = self.num_blocks
        if hasattr(self, "dst_region_num_blocks"):
            self.dst_region_num_blocks[self.engine_id] = list(self.region_num_blocks)
            self.dst_region_group_ids[self.engine_id] = list(self.region_group_ids)
            self.dst_uses_region_group_mapping[self.engine_id] = (
                self._uses_region_group_mapping
            )
            self.dst_region_mem_types[self.engine_id] = list(self.region_mem_types)
        (
            self.src_xfer_handles_by_block_size[self.block_size],
            self.src_blocks_data,
        ) = self.register_local_xfer_handler(self.block_size)
        if hasattr(self, "src_blocks_data_by_block_size"):
            self.src_blocks_data_by_block_size[self.block_size] = self.src_blocks_data

    def _setup_host_wire(
        self,
        kv_caches: dict[str, torch.Tensor],
        kv_cache_scales: dict[str, torch.Tensor] | None = None,
    ) -> dict[str, torch.Tensor]:
        from ..ilu_nixl_common.fp8_hetero.host_pool import HostKVPool
        from ..ilu_nixl_common.fp8_hetero.quant import resolve_compute_scales
        from ..ilu_nixl_common.fp8_hetero.stager import HostWireStager
        from ..ilu_nixl_common.fp8_hetero.staging import StagingPipeline
        from ..ilu_nixl_common.fp8_hetero.wire_layout import (
            WirePlan,
            stage_rows,
            stage_unit_bytes,
        )

        if self._physical_blocks_per_logical_kv_block != 1:
            raise ValueError(
                "Host wire staging requires one physical block per logical KV "
                f"block; got {self._physical_blocks_per_logical_kv_block}"
            )
        plan = WirePlan.build(self.vllm_config, self.kv_cache_config)
        pool = HostKVPool(plan, self.num_blocks, pinned=True)
        self.host_xfer_buffers = pool.layer_views
        device = next(iter(kv_caches.values())).device
        self._cuda_device_id = max(device.index or 0, 0)
        resolved_scales = resolve_compute_scales(
            self.vllm_config, plan, kv_caches, kv_cache_scales
        )
        pipeline = StagingPipeline(
            plan,
            pool,
            kv_caches,
            rows=stage_rows(
                self.vllm_config,
                self.kv_cache_config.kv_cache_groups,
                False,
                self._hetero_cfg.staging_blocks,
            ),
            unit_bytes=stage_unit_bytes(
                self.kv_cache_config.kv_cache_groups,
                self.kv_cache_config.wire_kv_cache_config.kv_cache_groups,
                False,
            ),
            device=device,
            compute_scales=resolved_scales,
        )
        self._wire_plan = plan
        self._pool = pool
        self._pipeline = pipeline
        self.nixl_memory_type = "DRAM"
        self._stager = HostWireStager(
            pipeline,
            pool,
            self._stage_inbox,
            self._chunk_inbox,
            self._push_writer_wake,
            self._cuda_device_id,
        )
        self._stager.start()
        return pool.layer_views

    def _init_packed_slab_registration(self, storage: Any) -> bool:
        with self._get_nixl_lifecycle_lock():
            if getattr(self, "_nixl_shutting_down", False):
                logger.warning(
                    "Skipping packed KV cache registration: NIXL shutdown in progress."
                )
                return False
            self.transfer_topo = self._new_push_transfer_topology()
            self.compat_hash = self._compute_push_compat_hash()
            if self._pool is not None:
                base_addr, total_size, self.device_id, _ = self._pool.nixl_reg_entry()
                assert total_size == storage.nbytes()
            else:
                total_size = storage.nbytes()
                base_addr = storage.data_ptr()
                if storage.device.type == "cpu":
                    self.device_id = 0
                    self.nixl_memory_type = "DRAM"
                else:
                    assert storage.device.index is not None
                    self.device_id = storage.device.index

            block_stride = total_size // self.num_blocks
            self.block_len_per_layer = [block_stride]
            self.block_stride_per_layer = [block_stride]
            self.num_regions = 1
            self.num_descs = self.num_blocks
            self.region_num_blocks = [self.num_blocks]
            self.region_mem_types = [self.nixl_memory_type]
            self.kv_caches_base_addr[self.engine_id][self.tp_rank] = [base_addr]

            descs = self.nixl_wrapper.get_reg_descs(
                [(base_addr, total_size, self.device_id, "")], self.nixl_memory_type
            )
            self.nixl_wrapper.register_memory(descs, backends=self.nixl_backends)
            self._registered_descs.append(descs)
            self.dst_num_blocks[self.engine_id] = self.num_blocks
            (
                self.src_xfer_handles_by_block_size[self.block_size],
                self.src_blocks_data,
            ) = self.register_local_xfer_handler(self.block_size)
            return True

    def _register_packed_kv_cache(
        self,
        storage: Any,
        kv_caches: dict[str, torch.Tensor] | None = None,
        active_layers: set[str] | None = None,
    ) -> bool:
        parent_packed = getattr(super(), "_register_packed_kv_cache", None)
        if self._wire_plan is None:
            if parent_packed is not None:
                parent_packed(storage)
                if getattr(self, "_nixl_shutting_down", False):
                    return False
            elif not self._init_packed_slab_registration(storage):
                return False
            packed_tensors = self.kv_cache_config.kv_cache_tensors
            layer_specs = self._layer_specs
        else:
            if not self._init_packed_slab_registration(storage):
                return False
            packed_tensors = self._wire_plan.wire_config.kv_cache_tensors
            layer_specs = self._wire_plan.wire_specs

        storage_base = storage.data_ptr()
        block_stride = (
            packed_tensors[0].block_stride
            if packed_tensors and getattr(packed_tensors[0], "block_stride", 0) > 0
            else self.block_len_per_layer[0]
        )
        assert all(tensor.block_stride == block_stride for tensor in packed_tensors)
        packing: dict[str, int] = {}
        for tensor in packed_tensors:
            layer_stride = int(getattr(tensor, "layer_stride", 0) or 0)
            members = getattr(tensor, "layers", None)
            if members is None:
                members = getattr(tensor, "shared_by", ())
            for idx, layer_name in enumerate(members):
                packing[layer_name] = (
                    tensor.offset + idx * layer_stride
                    if len(members) > 1 and layer_stride > 0
                    else tensor.offset
                )
        if kv_caches:
            for layer_name, cache in kv_caches.items():
                if layer_name in packing:
                    actual_offset = cache.data_ptr() - storage_base
                    if actual_offset != packing[layer_name]:
                        raise ValueError(
                            f"Packed cache view offset mismatch for {layer_name}: "
                            f"view={actual_offset}, planned={packing[layer_name]}"
                        )

        base_addrs: list[int] = []
        block_lens: list[int] = []
        region_page_ratios: list[int] = []
        layer_region_ids: dict[str, list[int]] = {}
        region_is_mla: list[bool] = []
        region_group_ids: list[int] = []
        region_names: list[str] = []

        for group_idx, group in enumerate(transfer_groups_of(self.kv_cache_config)):
            for layer_name in group.layer_names:
                if active_layers is not None and layer_name not in active_layers:
                    continue
                spec = layer_specs[layer_name]
                if isinstance(spec, UniformTypeKVCacheSpecs):
                    spec = spec.kv_cache_specs[layer_name]
                offset = packing[layer_name]
                if self._wire_plan is not None:
                    base_ratio = self._wire_plan.page_ratios[layer_name]
                    sub_ratio = subpage_ratio_for(
                        spec, self._wire_plan.decode_block_size
                    )
                    ratio = base_ratio * sub_ratio
                    page_len = (
                        spec.page_size_bytes
                        // self._physical_blocks_per_logical_kv_block
                    )
                    assert page_len % ratio == 0, (
                        f"Wire page {layer_name} ({page_len}B) is not divisible "
                        f"by subpage ratio {ratio}"
                    )
                    block_len = page_len // ratio
                    assert offset + page_len <= block_stride
                else:
                    ratio = 1
                    block_len = (
                        spec.page_size_bytes
                        // self._physical_blocks_per_logical_kv_block
                    )
                    assert offset + block_len <= block_stride
                layer_region_ids[layer_name] = [len(base_addrs)]
                base_addrs.append(storage_base + offset)
                block_lens.append(block_len)
                region_page_ratios.append(ratio)
                region_is_mla.append(
                    isinstance(spec, (MLAAttentionSpec, SlidingWindowMLASpec))
                )
                region_group_ids.append(group_idx)
                region_names.append(layer_name)

        old_handle = self.src_xfer_handles_by_block_size.pop(self.block_size, None)
        if old_handle is not None:
            self.nixl_wrapper.release_dlist_handle(old_handle)
        self.kv_caches_base_addr[self.engine_id][self.tp_rank] = base_addrs
        self.block_len_per_layer = block_lens
        self.block_stride_per_layer = [block_stride] * len(base_addrs)
        self.packed_block_stride = block_stride
        self.layer_region_ids = layer_region_ids
        self._region_is_mla = region_is_mla
        self._region_page_ratios = region_page_ratios
        counts = [self.num_blocks * ratio for ratio in self._region_page_ratios]
        self._region_desc_offsets = np.cumsum(
            [0, *counts[:-1]], dtype=np.int64
        ).tolist()
        self.num_regions = len(base_addrs)
        self.num_descs = sum(counts)
        self.region_num_blocks = counts
        self.region_group_ids = region_group_ids
        self._uses_region_group_mapping = len(set(region_group_ids)) > 1
        self.region_names = region_names
        mem_type = getattr(self, "nixl_memory_type", "VRAM")
        self.region_mem_types = [mem_type] * self.num_regions
        if hasattr(self, "dst_region_num_blocks"):
            self.dst_region_num_blocks[self.engine_id] = list(counts)
            self.dst_region_group_ids[self.engine_id] = list(region_group_ids)
            self.dst_uses_region_group_mapping[self.engine_id] = (
                self._uses_region_group_mapping
            )
            self.dst_region_mem_types[self.engine_id] = list(self.region_mem_types)
        (
            self.src_xfer_handles_by_block_size[self.block_size],
            self.src_blocks_data,
        ) = self.register_local_xfer_handler(self.block_size)
        if hasattr(self, "src_blocks_data_by_block_size"):
            self.src_blocks_data_by_block_size[self.block_size] = self.src_blocks_data
        return True

    def _resolve_mamba_aux_sizes(self) -> tuple[int, ...]:
        return resolve_mamba_aux_sizes(self)

    @staticmethod
    def _padded_hma_layer_sort_key(layer_name: str) -> tuple[bool, int, str]:
        is_extra = is_mtp_layer_name(layer_name)
        try:
            layer_idx = extract_layer_index(layer_name)
        except (AssertionError, ValueError):
            layer_idx = 0
        return (is_extra, layer_idx, layer_name)

    def _normalize_padded_hma_kv_caches(
        self,
        kv_caches: dict[str, torch.Tensor],
    ) -> tuple[dict[str, torch.Tensor], dict[int, int]]:
        """Normalize or defer padded HMA side-caches without clobbering shared pools.

        When a compressed side-cache (such as Qwen4Exp ``QSACompressedKeyCache``)
        declares ``page_size_padded`` to unify ``block_size`` across HMA groups,
        each block occupies ``payload_bytes < block_stride``:
        - If the view owns a distinct ``base_addr``, wrap it to its allocated
          ``(num_blocks, block_stride)`` byte span for upstream partitioning and
          shrink ``block_len_per_layer`` back to ``payload_bytes``.
        - If the view shares ``base_addr`` with a full-page or Mamba sibling in
          the same HMA ``KVCacheTensor`` pool, defer it out of upstream base-addr
          deduplication and append a dedicated virtual FA region with
          ``block_len = payload_bytes`` and ``block_stride = block_stride`` so
          full-page attention blocks keep their full ``block_stride`` transfer
          length while the side-cache transfers only ``payload_bytes``.
        """
        self._deferred_padded_hma_regions = []
        self._explicit_layer_region_id = {}
        if (
            getattr(self, "use_host_buffer", False)
            or getattr(self, "_is_csa_linear", False)
            or not kv_caches
        ):
            return kv_caches, {}
        layer_specs = getattr(self, "_layer_specs", {}) or {}
        kv_cfg = getattr(self, "kv_cache_config", None)
        group_by_layer = getattr(kv_cfg, "transfer_group_index_by_layer", {}) or {}
        transfer_groups = getattr(kv_cfg, "transfer_groups", ()) or ()
        default_logical_blocks = int(
            getattr(kv_cfg, "num_blocks", getattr(self, "_logical_num_blocks", 0)) or 0
        )
        phys_ratio = int(getattr(self, "_physical_blocks_per_logical_kv_block", 1) or 1)
        if default_logical_blocks <= 0 or phys_ratio <= 0:
            return kv_caches, {}

        default_mem_type = getattr(self, "nixl_memory_type", "VRAM")
        non_padded_addrs: set[int] = set()
        covered_storages: dict[tuple[int, str, bool], int] = {}
        padded_candidates: list[
            tuple[
                str,
                torch.Tensor,
                Any,
                int | None,
                bool,
                int,
                int,
                int,
                Any,
                int,
                int,
                str,
                bool,
            ]
        ] = []
        normalized: dict[str, torch.Tensor] = {}
        padded_block_len_by_addr: dict[int, int] = {}
        changed = False

        for layer_name, cache in kv_caches.items():
            spec = layer_specs.get(layer_name)
            if isinstance(spec, UniformTypeKVCacheSpecs):
                spec = spec.kv_cache_specs.get(layer_name)
            group_idx = group_by_layer.get(layer_name)
            is_host_resident = bool(
                group_idx is not None
                and group_idx < len(transfer_groups)
                and getattr(transfer_groups[group_idx], "host_resident", False)
            )
            mem_type = "DRAM" if cache.device.type == "cpu" else default_mem_type
            storage = cache.untyped_storage()
            storage_nbytes = int(storage.nbytes())
            skey = (int(storage.data_ptr()), mem_type, is_host_resident)
            is_candidate_spec = (
                spec is not None
                and not isinstance(spec, (MambaSpec, KpoolTailSpec, CircularBufferSpec))
                and (
                    getattr(spec, "page_size_padded", None) is not None
                    or isinstance(spec, (MLAAttentionSpec, SlidingWindowMLASpec))
                )
            )
            if not is_candidate_spec or cache.ndim < 2:
                normalized[layer_name] = cache
                if spec is not None:
                    non_padded_addrs.add(int(cache.data_ptr()))
                    covered_storages[skey] = max(
                        covered_storages.get(skey, 0), storage_nbytes
                    )
                continue

            logical_blocks = (
                int(getattr(kv_cfg, "hisparse_host_num_blocks", 0) or 0)
                if is_host_resident
                else default_logical_blocks
            )
            expected_blocks = logical_blocks * phys_ratio
            if expected_blocks <= 0 or int(cache.shape[0]) != expected_blocks:
                normalized[layer_name] = cache
                non_padded_addrs.add(int(cache.data_ptr()))
                covered_storages[skey] = max(
                    covered_storages.get(skey, 0), storage_nbytes
                )
                continue

            elem_size = cache.element_size()
            block_stride = int(cache.stride(0)) * elem_size
            payload_bytes = int(cache[0].numel()) * elem_size
            byte_offset = int(cache.storage_offset()) * elem_size
            span_end = byte_offset + expected_blocks * block_stride
            is_padded_view = (
                getattr(spec, "page_size_padded", None) is not None
                and 0 < payload_bytes < block_stride
            )
            # An unpadded full-page MLA side-cache (e.g. Qwen4Exp QSA with
            # enable_prefix_caching=False) can share base_addr with a non-MLA
            # FullAttention/Mamba primary in the same HMA KVCacheTensor pool.
            # Deferring it avoids corrupting the primary's _region_is_mla flag.
            is_unpadded_mla_view = (
                getattr(spec, "page_size_padded", None) is None
                and isinstance(spec, (MLAAttentionSpec, SlidingWindowMLASpec))
                and 0 < payload_bytes == block_stride
            )
            if (
                cache[0].is_contiguous()
                and (is_padded_view or is_unpadded_mla_view)
                and storage_nbytes >= span_end
            ):
                padded_candidates.append(
                    (
                        layer_name,
                        cache,
                        spec,
                        group_idx,
                        is_host_resident,
                        expected_blocks,
                        payload_bytes,
                        block_stride,
                        storage,
                        storage_nbytes,
                        byte_offset,
                        mem_type,
                        is_padded_view,
                    )
                )
            else:
                normalized[layer_name] = cache
                non_padded_addrs.add(int(cache.data_ptr()))
                covered_storages[skey] = max(
                    covered_storages.get(skey, 0), storage_nbytes
                )

        # Prefer larger payload primaries before smaller side-caches when two
        # padded views share the same backing base_addr.
        padded_candidates.sort(
            key=lambda item: (
                -item[6],
                *self._padded_hma_layer_sort_key(item[0]),
            )
        )
        padded_primary_sig_by_addr: dict[int, tuple[int, int, int, bool, str]] = {}
        deferred_by_sig: dict[
            tuple[int, int, int, int, bool, str],
            tuple[list[str], list[int]],
        ] = {}

        for (
            layer_name,
            cache,
            spec,
            group_idx,
            is_host_resident,
            expected_blocks,
            payload_bytes,
            block_stride,
            storage,
            storage_nbytes,
            byte_offset,
            mem_type,
            is_padded_view,
        ) in padded_candidates:
            base_addr = int(cache.data_ptr())
            is_mla = isinstance(spec, (MLAAttentionSpec, SlidingWindowMLASpec))
            sig = (payload_bytes, block_stride, expected_blocks, is_mla, mem_type)
            skey = (int(storage.data_ptr()), mem_type, is_host_resident)
            storage_covered = covered_storages.get(skey, 0) >= storage_nbytes
            has_conflicting_primary = base_addr in non_padded_addrs or (
                base_addr in padded_primary_sig_by_addr
                and padded_primary_sig_by_addr[base_addr] != sig
            )
            if has_conflicting_primary:
                if not storage_covered:
                    raise RuntimeError(
                        f"Padded HMA side-cache {layer_name!r} shares base_addr "
                        f"{base_addr:#x} with a conflicting primary view whose "
                        "storage is not covered for deferred registration."
                    )
                full_sig = (
                    base_addr,
                    payload_bytes,
                    block_stride,
                    expected_blocks,
                    is_mla,
                    mem_type,
                )
                members, gids = deferred_by_sig.setdefault(full_sig, ([], []))
                members.append(layer_name)
                if group_idx is not None and int(group_idx) not in gids:
                    gids.append(int(group_idx))
                changed = True
                continue

            if not is_padded_view:
                normalized[layer_name] = cache
                padded_primary_sig_by_addr.setdefault(base_addr, sig)
                covered_storages[skey] = max(
                    covered_storages.get(skey, 0), storage_nbytes
                )
                continue

            full_view = torch.empty(0, dtype=torch.uint8, device=cache.device).set_(
                storage,
                byte_offset,
                (expected_blocks, block_stride),
                (block_stride, 1),
            )
            normalized[layer_name] = full_view
            padded_primary_sig_by_addr[base_addr] = sig
            padded_block_len_by_addr[base_addr] = payload_bytes
            covered_storages[skey] = max(covered_storages.get(skey, 0), storage_nbytes)
            changed = True

        self._deferred_padded_hma_regions = [
            (*full_sig, members, gids)
            for full_sig, (members, gids) in deferred_by_sig.items()
        ]
        return (normalized if changed else kv_caches), padded_block_len_by_addr

    def _apply_padded_hma_block_lens(self, base_addresses: list[int]) -> None:
        padded_by_addr = getattr(self, "_padded_block_len_by_addr", None)
        if not padded_by_addr:
            return
        for region_idx, base_addr in enumerate(base_addresses):
            payload_len = padded_by_addr.get(int(base_addr))
            if payload_len is not None and region_idx < len(self.block_len_per_layer):
                self.block_len_per_layer[region_idx] = payload_len

    def _append_deferred_padded_hma_regions(self) -> None:
        deferred = getattr(self, "_deferred_padded_hma_regions", None) or []
        self._padded_block_len_by_addr = {}
        if not deferred:
            return
        base_addrs = self.kv_caches_base_addr[self.engine_id][self.tp_rank]
        if getattr(self, "_has_mamba", False) and not getattr(
            self, "_ssm_region_indices", None
        ):
            # Inspect actual pre-existing local regions rather than global
            # PP-projected _group_spec_types so an attention-only PP stage
            # (with an empty projected Mamba group) never mislabels attention
            # regions as SSM.
            layer_specs = getattr(self, "_layer_specs", None) or {}
            pre_members = getattr(self, "region_members", None)
            pre_names = getattr(self, "region_names", None) or ()
            ssm_indices: list[int] = []
            for rid in range(len(base_addrs)):
                names = (
                    pre_members[rid]
                    if isinstance(pre_members, list) and rid < len(pre_members)
                    else ([pre_names[rid]] if rid < len(pre_names) else [])
                )
                if any(
                    isinstance(
                        spec.kv_cache_specs.get(name)
                        if isinstance(
                            spec := layer_specs.get(name), UniformTypeKVCacheSpecs
                        )
                        else spec,
                        MambaSpec,
                    )
                    for name in names
                ):
                    ssm_indices.append(rid)
            if ssm_indices:
                self._ssm_region_indices = ssm_indices
        explicit_map: dict[str, int] = {}
        region_members = getattr(self, "region_members", None)
        track_members = isinstance(region_members, list) and len(region_members) == len(
            base_addrs
        )
        appended_region_indices: list[int] = []
        appended_region_names: list[str] = []
        appended_region_group_ids: list[int] = []

        for (
            base_addr,
            payload_bytes,
            block_stride,
            expected_blocks,
            is_mla,
            mem_type,
            member_layers,
            group_ids,
        ) in deferred:
            region_idx = len(base_addrs)
            reg_blocks = int(expected_blocks)
            group_id = int(group_ids[0]) if len(group_ids) == 1 else -1
            base_addrs.append(int(base_addr))
            self.block_len_per_layer.append(int(payload_bytes))
            self.block_stride_per_layer.append(int(block_stride))
            self.region_num_blocks.append(reg_blocks)
            self.region_group_ids.append(group_id)
            self.region_names.append(member_layers[0])
            self.region_mem_types.append(mem_type)
            self._region_is_mla.append(bool(is_mla))
            if track_members:
                region_members.append(list(member_layers))
            for layer_name in member_layers:
                explicit_map[layer_name] = region_idx
                appended_region_indices.append(region_idx)
                appended_region_names.append(layer_name)
                appended_region_group_ids.append(group_id)

        self._explicit_layer_region_id = explicit_map
        self.num_regions = len(base_addrs)
        raw_xfer_indices = getattr(self, "_transfer_layer_region_indices", None)
        if raw_xfer_indices:
            prev_len = len(raw_xfer_indices)
            raw_xfer_names = getattr(self, "_transfer_layer_names", None)
            if raw_xfer_names is not None and len(raw_xfer_names) == prev_len:
                self._transfer_layer_names = (
                    *tuple(raw_xfer_names),
                    *appended_region_names,
                )
            raw_xfer_gids = getattr(self, "_transfer_layer_group_ids", None)
            if raw_xfer_gids is not None and len(raw_xfer_gids) == prev_len:
                self._transfer_layer_group_ids = (
                    *tuple(raw_xfer_gids),
                    *appended_region_group_ids,
                )
            self._transfer_layer_region_indices = (
                *tuple(int(i) for i in raw_xfer_indices),
                *appended_region_indices,
            )
        xfer_indices = getattr(self, "_transfer_layer_region_indices", ())
        xfer_region_num_blocks = (
            [self.region_num_blocks[i] for i in xfer_indices]
            if xfer_indices
            else list(self.region_num_blocks)
        )
        self.num_descs = sum(xfer_region_num_blocks)
        self._uses_region_group_mapping = len(set(self.region_group_ids)) > 1
        self._mixed_mem_types = len(set(self.region_mem_types)) > 1
        if hasattr(self, "dst_region_num_blocks"):
            self.dst_region_num_blocks[self.engine_id] = list(xfer_region_num_blocks)
            self.dst_region_group_ids[self.engine_id] = list(self.region_group_ids)
            self.dst_uses_region_group_mapping[self.engine_id] = (
                self._uses_region_group_mapping
            )
            self.dst_region_mem_types[self.engine_id] = list(self.region_mem_types)

        old_handle = self.src_xfer_handles_by_block_size.pop(self.block_size, None)
        if old_handle is not None:
            self.nixl_wrapper.release_dlist_handle(old_handle)
        (
            self.src_xfer_handles_by_block_size[self.block_size],
            self.src_blocks_data,
        ) = self.register_local_xfer_handler(self.block_size)
        if hasattr(self, "src_blocks_data_by_block_size"):
            self.src_blocks_data_by_block_size[self.block_size] = self.src_blocks_data

    def _build_fa_local(
        self, base_addresses: list[int], block_size_ratio: int
    ) -> np.ndarray:
        self._apply_padded_hma_block_lens(base_addresses)
        if getattr(self, "_virtual_packed_regions", False):
            if block_size_ratio != 1:
                raise ValueError(
                    "Packed virtual IluNixlPush descriptors do not support a "
                    "remote logical block-size mismatch"
                )
            regions = regions_by_id(self.transfer_regions)
            blocks_data: list[tuple[int, int, int]] = []
            for region_id in range(self.num_regions):
                region = regions[region_id]
                if region.physical_backing_id >= len(base_addresses):
                    raise ValueError(
                        "Packed virtual region references an unregistered "
                        f"physical backing: region={region_id}, "
                        f"backing={region.physical_backing_id}"
                    )
                backing_base = base_addresses[region.physical_backing_id]
                region_blocks = region.num_blocks or self.num_blocks
                for block_id in range(region_blocks):
                    blocks_data.append(
                        virtual_slot_desc(
                            backing_base,
                            block_id,
                            region.block_stride,
                            region.byte_offset,
                            region.block_len,
                            self.device_id,
                        )
                    )
            return (
                np.asarray(blocks_data, dtype=np.uint64)
                if blocks_data
                else np.empty((0, 3), dtype=np.uint64)
            )
        if not self.packed_block_stride:
            return super()._build_fa_local(base_addresses, block_size_ratio)
        region_page_ratios = getattr(self, "_region_page_ratios", ())
        custom_page_ratios = len(region_page_ratios) == len(base_addresses)
        if not custom_page_ratios:
            logical_blocks = np.repeat(
                np.arange(self.num_blocks, dtype=np.uint64), block_size_ratio
            )
            ratios = [block_size_ratio] * len(base_addresses)
        else:
            logical_blocks = None
            ratios = region_page_ratios
        parts = []
        for region_id, (base_addr, ratio) in enumerate(zip(base_addresses, ratios)):
            region_blocks = (
                logical_blocks
                if logical_blocks is not None
                else np.repeat(np.arange(self.num_blocks, dtype=np.uint64), ratio)
            )
            block_len = self.block_len_per_layer[region_id] // (
                1 if custom_page_ratios else block_size_ratio
            )
            subblock_offsets = np.tile(
                np.arange(ratio, dtype=np.uint64) * block_len,
                self.num_blocks,
            )
            addrs = (
                base_addr + region_blocks * self.packed_block_stride + subblock_offsets
            )
            parts.append(self._stack_descs(addrs, block_len, self.device_id))
        return np.concatenate(parts)

    def _build_fa_remote(
        self,
        plan: Any,
        nixl_agent_meta: IluNixlPushAgentMetadata,
        block_size_ratio: int,
    ) -> np.ndarray:
        assert self.transfer_topo is not None
        assert nixl_agent_meta.kv_caches_base_addr, (
            "Remote KV cache base addresses must not be empty."
        )
        first_attn_idx = next(
            (i for i, t in enumerate(self._group_spec_types) if _is_attention_spec(t)),
            None,
        )
        fa_group_idx = _sharded_attention_group_idx(self._group_spec_types)
        if fa_group_idx is None:
            return np.empty((0, 3), dtype=np.uint64)
        attn_groups = [
            i for i, t in enumerate(self._group_spec_types) if _is_attention_spec(t)
        ]
        uniform_attn_splits = (
            len({tuple(plan.source_ranks_per_group[g]) for g in attn_groups}) <= 1
        )
        split_reads = len(plan.source_ranks_per_group[fa_group_idx])
        if (
            not self.packed_block_stride
            and uniform_attn_splits
            and fa_group_idx == first_attn_idx
            and split_reads > 0
        ):
            return super()._build_fa_remote(plan, nixl_agent_meta, block_size_ratio)
        if self.packed_block_stride:
            block_arange = np.arange(nixl_agent_meta.num_blocks, dtype=np.uint64)
            parts = []
            for region_id, base_addr in enumerate(nixl_agent_meta.kv_caches_base_addr):
                replicated = self._is_region_replicated(region_id)
                reg_group = self._region_attention_group_idx(region_id, fa_group_idx)
                reg_splits = (
                    len(plan.source_ranks_per_group[reg_group])
                    if reg_group is not None
                    and reg_group < len(plan.source_ranks_per_group)
                    else split_reads
                )
                block_len = self.block_len_per_layer[region_id]
                remote_block_len = block_len // block_size_ratio
                if block_size_ratio > 1:
                    block_len = remote_block_len
                if replicated or reg_splits == 0:
                    num_reads = 1
                    rank_offset = 0
                else:
                    num_reads = reg_splits
                    rank_offset = (
                        self._region_rank_offset_factor(
                            plan, reg_group, nixl_agent_meta
                        )
                        * remote_block_len
                    )
                transfer_len = block_len // num_reads
                addrs = (
                    base_addr
                    + rank_offset
                    + block_arange * nixl_agent_meta.packed_block_stride
                )
                parts.append(
                    self._stack_descs(addrs, transfer_len, nixl_agent_meta.device_id)
                )
            return np.concatenate(parts)

        region_num_blocks = nixl_agent_meta.region_num_blocks or [
            nixl_agent_meta.num_blocks
        ] * len(nixl_agent_meta.kv_caches_base_addr)
        block_strides = nixl_agent_meta.block_strides or nixl_agent_meta.block_lens
        xfer_indices = getattr(self, "_transfer_layer_region_indices", ())
        use_layer_name_routing = len(xfer_indices) == len(
            nixl_agent_meta.kv_caches_base_addr
        )
        parts = []
        for i, base_addr in enumerate(nixl_agent_meta.kv_caches_base_addr):
            local_region = xfer_indices[i] if use_layer_name_routing else i
            replicated = self._is_region_replicated(local_region)
            reg_group = self._region_attention_group_idx(local_region, fa_group_idx)
            reg_splits = (
                len(plan.source_ranks_per_group[reg_group])
                if reg_group is not None
                and reg_group < len(plan.source_ranks_per_group)
                else split_reads
            )
            local_block_len = self.block_len_per_layer[local_region]
            remote_kv_block_len = local_block_len // block_size_ratio
            if block_size_ratio > 1:
                local_block_len = remote_kv_block_len
            if replicated or reg_splits == 0:
                num_reads = 1
                rank_offset = 0
            else:
                num_reads = reg_splits
                rank_offset = (
                    self._region_rank_offset_factor(plan, reg_group, nixl_agent_meta)
                    * remote_kv_block_len
                )
            transfer_len = local_block_len // num_reads
            block_arange = np.arange(region_num_blocks[i], dtype=np.uint64)
            addrs = base_addr + rank_offset + block_arange * block_strides[i]
            parts.append(
                self._stack_descs(addrs, transfer_len, nixl_agent_meta.device_id)
            )
        return np.concatenate(parts)

    def initialize_host_xfer_buffer(self, kv_caches: dict[str, torch.Tensor]) -> None:
        if self._host_staging_producer:
            return
        super().initialize_host_xfer_buffer(kv_caches)

    def _append_hybrid_compressed_scale_regions(
        self,
        active_kv_caches: dict[str, Any],
        *,
        kv_cache_scales: dict[str, torch.Tensor] | None = None,
    ) -> None:
        """Register and append compact quantized-KV scale regions on the non-packed path.

        Hybrid Mamba+Attention models (e.g. GLM-5.3-Flash with 34 KDA + 12 MLA
        layers) bypass virtual-packed registration. This helper registers the
        shared compact FP16 scale storage once with NIXL, appends one dense FA
        region per unique scale slice (preserving existing ``_ssm_region_indices``
        and keeping all FA descriptors ahead of SSM descriptors), and rebuilds
        local transfer handles.
        """
        from vllm_iluvatar.models.deepseek_v41.compressed_kv import (
            is_quantized_main_spec,
        )
        from vllm_iluvatar.models.deepseek_v41.indexer_kv import (
            is_split_indexer_spec,
        )

        kv_cache_config = getattr(self, "kv_cache_config", None)
        if kv_cache_config is None:
            return
        specs = layer_specs_for_config(kv_cache_config)
        paired_layers = [
            layer_name
            for layer_name in active_kv_caches
            if layer_name in specs
            and (
                is_quantized_main_spec(specs[layer_name])
                or is_split_indexer_spec(specs[layer_name])
            )
        ]
        if not paired_layers:
            return
        if self.use_host_buffer:
            raise NotImplementedError(
                "Hybrid compressed KV scale push does not support host transfer buffers"
            )

        compilation_cfg = getattr(self.vllm_config, "compilation_config", None)
        forward_context = (
            getattr(compilation_cfg, "static_forward_context", {})
            if compilation_cfg is not None
            else {}
        )
        logical_num_blocks = int(
            getattr(self, "_logical_num_blocks", self.kv_cache_config.num_blocks)
        )
        physical_per_logical = max(
            int(getattr(self, "_physical_blocks_per_logical_kv_block", 1) or 1), 1
        )
        if self.num_blocks != logical_num_blocks * physical_per_logical:
            raise ValueError(
                "Hybrid compressed KV scale registration block count mismatch: "
                f"num_blocks={self.num_blocks}, logical={logical_num_blocks}, "
                f"physical_per_logical={physical_per_logical}"
            )

        layer_groups = layer_to_groups(self.kv_cache_config)
        base_addrs = self.kv_caches_base_addr[self.engine_id][self.tp_rank]
        old_num_regions = len(base_addrs)
        has_block_strides = (
            isinstance(getattr(self, "block_stride_per_layer", None), list)
            and len(self.block_stride_per_layer) == old_num_regions
        )
        has_region_num_blocks = (
            isinstance(getattr(self, "region_num_blocks", None), list)
            and len(self.region_num_blocks) == old_num_regions
        )
        has_region_group_ids = (
            isinstance(getattr(self, "region_group_ids", None), list)
            and len(self.region_group_ids) == old_num_regions
        )
        has_region_names = (
            isinstance(getattr(self, "region_names", None), list)
            and len(self.region_names) == old_num_regions
        )
        has_region_mem_types = (
            isinstance(getattr(self, "region_mem_types", None), list)
            and len(self.region_mem_types) == old_num_regions
        )
        has_region_is_mla = (
            isinstance(getattr(self, "_region_is_mla", None), list)
            and len(self._region_is_mla) == old_num_regions
        )
        has_region_members = (
            isinstance(getattr(self, "region_members", None), list)
            and len(self.region_members) == old_num_regions
        )
        xfer_names = list(getattr(self, "_transfer_layer_names", ()) or ())
        xfer_rids = list(getattr(self, "_transfer_layer_region_indices", ()) or ())
        xfer_gids = list(getattr(self, "_transfer_layer_group_ids", ()) or ())
        has_xfer_layer_routing = bool(xfer_rids)

        storage_regs: dict[tuple[str, int], tuple[int, int, int, str]] = {}
        storage_sizes: dict[int, int] = {}
        scale_slice_to_rid: dict[tuple[int, int, int], int] = {}
        registered_scales: dict[str, torch.Tensor] = {}

        for layer_name in paired_layers:
            spec = specs[layer_name]
            scales = (kv_cache_scales or {}).get(layer_name)
            if scales is None and layer_name in forward_context:
                scales = getattr(forward_context[layer_name], "kv_cache_scales", None)
            if not isinstance(scales, torch.Tensor):
                raise ValueError(
                    f"{layer_name}: compressed KV push registration requires its scale plane"
                )

            scale_name = f"{layer_name}.kv_cache_scales"
            storage = scales.untyped_storage()
            storage_base = int(storage.data_ptr())
            storage_nbytes = int(storage.nbytes())
            if storage.device.type == "cpu":
                backing_mem_type = "DRAM"
                dev_id = 0
            else:
                backing_mem_type = self.nixl_memory_type
                dev_id = (
                    int(storage.device.index)
                    if storage.device.index is not None
                    else max(int(scales.get_device()), 0)
                )
            if backing_mem_type != self.nixl_memory_type:
                raise NotImplementedError(
                    "NixlPushConnector does not support mixed-memory KV caches "
                    f"({scale_name}: scale={backing_mem_type}, "
                    f"payload={self.nixl_memory_type})"
                )

            if is_quantized_main_spec(spec):
                fmt = resolve_quantized_kv_format(spec.cache_dtype_str)
                rows_per_page = fmt.rows_per_page(spec.head_size)
                groups = fmt.scale_groups(spec.head_size)
                scale_page_bytes = fmt.scale_page_bytes(spec.head_size)
                if (
                    scales.dtype is not torch.float16
                    or scales.ndim != 3
                    or tuple(scales.shape[1:]) != (rows_per_page, groups)
                    or scales.stride(2) != 1
                    or scales.stride(1) != groups
                    or scales.stride(0) != rows_per_page * groups
                    or scales.shape[0] % logical_num_blocks != 0
                ):
                    raise ValueError(
                        f"{layer_name}: hybrid push requires dense FP16 scale plane "
                        f"[N*k, {rows_per_page}, {groups}], got shape={tuple(scales.shape)} "
                        f"stride={tuple(scales.stride())} dtype={scales.dtype}"
                    )
                kernel_blocks = scales.shape[0] // logical_num_blocks
                logical_scale_bytes = kernel_blocks * scale_page_bytes
                if logical_scale_bytes % physical_per_logical != 0:
                    raise ValueError(
                        f"{layer_name}: scale logical block ({logical_scale_bytes}B) "
                        f"is not divisible by physical_per_logical={physical_per_logical}"
                    )
                phys_block_len = logical_scale_bytes // physical_per_logical
                phys_block_stride = phys_block_len
            else:
                if (
                    scales.dtype is not torch.float32
                    or scales.ndim != 2
                    or scales.stride(1) != 1
                    or scales.stride(0) != scales.shape[1]
                ):
                    raise ValueError(
                        f"{layer_name}: invalid hybrid split indexer scale geometry"
                    )
                total_bytes = scales.numel() * 4
                if total_bytes % self.num_blocks != 0:
                    raise ValueError(
                        f"{layer_name}: indexer scale bytes ({total_bytes}) not divisible "
                        f"by num_blocks={self.num_blocks}"
                    )
                phys_block_len = total_bytes // self.num_blocks
                phys_block_stride = phys_block_len

            scale_base_addr = int(scales.data_ptr())
            view_offset = scale_base_addr - storage_base
            if (
                view_offset < 0
                or view_offset + self.num_blocks * phys_block_stride > storage_nbytes
            ):
                raise ValueError(
                    f"{scale_name}: scale descriptor span exceeds its backing storage"
                )

            if storage_base in storage_sizes:
                validate_registered_allocation_alias(
                    base_address=storage_base,
                    registered_nbytes=storage_sizes[storage_base],
                    expected_nbytes=storage_nbytes,
                    layer_name=scale_name,
                )
            else:
                storage_sizes[storage_base] = storage_nbytes
                storage_regs[(backing_mem_type, storage_base)] = (
                    storage_base,
                    storage_nbytes,
                    dev_id,
                    "",
                )

            registered_scales[layer_name] = scales
            slice_key = (scale_base_addr, phys_block_len, phys_block_stride)
            scale_rid = scale_slice_to_rid.get(slice_key)
            if scale_rid is None:
                scale_rid = len(base_addrs)
                scale_slice_to_rid[slice_key] = scale_rid
                base_addrs.append(scale_base_addr)
                self.block_len_per_layer.append(phys_block_len)
                if has_block_strides:
                    self.block_stride_per_layer.append(phys_block_stride)
                if has_region_num_blocks:
                    self.region_num_blocks.append(self.num_blocks)
                if has_region_group_ids:
                    gids = layer_groups.get(layer_name, [])
                    self.region_group_ids.append(gids[0] if len(gids) == 1 else -1)
                if has_region_names:
                    self.region_names.append(scale_name)
                if has_region_mem_types:
                    self.region_mem_types.append(backing_mem_type)
                if has_region_is_mla:
                    self._region_is_mla.append(True)
                if has_region_members:
                    self.region_members.append([scale_name])
                if has_xfer_layer_routing:
                    gids = layer_groups.get(layer_name, [])
                    xfer_names.append(scale_name)
                    xfer_rids.append(scale_rid)
                    xfer_gids.append(gids[0] if len(gids) == 1 else -1)
            elif (
                has_region_members and scale_name not in self.region_members[scale_rid]
            ):
                self.region_members[scale_rid].append(scale_name)

            self.layer_region_ids[scale_name] = [scale_rid]

        self._registered_scale_caches = registered_scales

        regs_by_mem_type: dict[str, list[tuple[int, int, int, str]]] = {}
        for (mem_type, _), entry in storage_regs.items():
            regs_by_mem_type.setdefault(mem_type, []).append(entry)
        for mem_type, entries in regs_by_mem_type.items():
            descs = self.nixl_wrapper.get_reg_descs(entries, mem_type)
            self.nixl_wrapper.register_memory(descs, backends=self.nixl_backends)
            self._registered_descs.append(descs)

        self.num_regions = len(base_addrs)
        if has_xfer_layer_routing:
            self._transfer_layer_names = tuple(xfer_names)
            self._transfer_layer_region_indices = tuple(xfer_rids)
            self._transfer_layer_group_ids = tuple(xfer_gids)
        if has_xfer_layer_routing and has_region_num_blocks:
            self.num_descs = sum(self.region_num_blocks[i] for i in xfer_rids)
        elif has_region_num_blocks:
            self.num_descs = sum(self.region_num_blocks)
        else:
            self.num_descs = self.num_regions * self.num_blocks

        if (
            hasattr(self, "dst_region_num_blocks")
            and self.engine_id in self.dst_region_num_blocks
        ):
            if has_region_num_blocks:
                self.dst_region_num_blocks[self.engine_id] = list(
                    self.region_num_blocks
                )
            if has_region_group_ids and hasattr(self, "dst_region_group_ids"):
                self.dst_region_group_ids[self.engine_id] = list(self.region_group_ids)
            if has_region_mem_types and hasattr(self, "dst_region_mem_types"):
                self.dst_region_mem_types[self.engine_id] = list(self.region_mem_types)

        old_handle = self.src_xfer_handles_by_block_size.pop(self.block_size, None)
        if old_handle is not None:
            self.nixl_wrapper.release_dlist_handle(old_handle)
        (
            self.src_xfer_handles_by_block_size[self.block_size],
            self.src_blocks_data,
        ) = self.register_local_xfer_handler(self.block_size)
        if hasattr(self, "src_blocks_data_by_block_size"):
            self.src_blocks_data_by_block_size[self.block_size] = self.src_blocks_data

    def _filter_covered_kpool_tail_caches(
        self, kv_caches: dict[str, torch.Tensor]
    ) -> dict[str, torch.Tensor]:
        """Drop KpoolTailSpec views already covered by a co-located indexer cache.

        Upstream ``NixlBaseConnectorWorker.register_kv_caches`` only recognizes
        compressed indexer owners when ``block_stride > physical_page_size``
        (logical-block views). Under compressed MLA (``i4g32``/``i8g64``), the
        co-located kpool indexer cache is already stored in dense kernel-block
        layout (``block_stride == physical_page_size``), so upstream misses the
        owner match and fails trying to split the logical-block tail view.
        """
        from vllm.v1.kv_cache_interface import KpoolTailSpec, MLAAttentionSpec

        kv_cache_config = getattr(self, "kv_cache_config", None)
        if kv_cache_config is None:
            return kv_caches
        specs = layer_specs_for_config(kv_cache_config)
        owners_by_ptr: dict[int, torch.Tensor] = {}
        for layer_name, cache in kv_caches.items():
            spec = specs.get(layer_name)
            if (
                isinstance(spec, MLAAttentionSpec)
                and spec.tokens_per_state > 1
                and isinstance(cache, torch.Tensor)
                and cache.is_contiguous()
            ):
                owners_by_ptr.setdefault(int(cache.data_ptr()), cache)

        if not owners_by_ptr:
            return kv_caches

        filtered: dict[str, torch.Tensor] = {}
        for layer_name, cache in kv_caches.items():
            spec = specs.get(layer_name)
            if isinstance(spec, KpoolTailSpec) and isinstance(cache, torch.Tensor):
                owner = owners_by_ptr.get(int(cache.data_ptr()))
                if owner is not None:
                    same_storage = (
                        owner.untyped_storage().data_ptr()
                        == cache.untyped_storage().data_ptr()
                    )
                    if cache.numel() == 0:
                        tail_end = int(cache.data_ptr())
                    else:
                        max_elem = sum(
                            (dim - 1) * stride
                            for dim, stride in zip(cache.shape, cache.stride())
                        )
                        tail_end = (
                            int(cache.data_ptr())
                            + (max_elem + 1) * cache.element_size()
                        )
                    owner_end = int(owner.data_ptr()) + int(owner.nbytes)
                    if same_storage and tail_end <= owner_end:
                        continue
            filtered[layer_name] = cache
        return filtered

    def register_kv_caches(
        self,
        kv_caches: dict[str, torch.Tensor],
        kv_cache_scales: dict[str, torch.Tensor] | None = None,
    ) -> None:
        with self._get_nixl_lifecycle_lock():
            if getattr(self, "_nixl_shutting_down", False):
                logger.warning(
                    "Skipping register_kv_caches: NIXL shutdown in progress."
                )
                return
            self._register_kv_caches_locked(kv_caches, kv_cache_scales=kv_cache_scales)

    def _register_kv_caches_locked(
        self,
        kv_caches: dict[str, torch.Tensor],
        kv_cache_scales: dict[str, torch.Tensor] | None = None,
    ) -> None:
        compute_caches = kv_caches
        skip_layers = get_skip_layers()
        skip_mtp_name = getattr(self, "dsv41_layout", None) is not None
        active_compute_caches = {
            layer_name: cache
            for layer_name, cache in compute_caches.items()
            if layer_name not in skip_layers
            and not (skip_mtp_name and "mtp" in layer_name)
        }
        self._skipped_layers = sorted(
            layer_name
            for layer_name in compute_caches
            if layer_name not in active_compute_caches
        )
        if not active_compute_caches:
            self._register_empty_rank(compute_caches)
            return

        if self._host_staging_producer:
            self._setup_host_wire(compute_caches, kv_cache_scales=kv_cache_scales)
            if getattr(self, "_nixl_shutting_down", False):
                self._stop_host_wire_on_shutdown()
                return
            assert self._pool is not None
            registered = self._register_packed_kv_cache(
                self._pool.storage(),
                active_layers=set(active_compute_caches),
            )
            if not registered or getattr(self, "_nixl_shutting_down", False):
                self._stop_host_wire_on_shutdown()
                return
            self.device_kv_caches = compute_caches
            self._normalize_single_pp_split(self.layer_region_ids)
            self.region_ids_by_group = self._build_region_ids_by_group(
                self.layer_region_ids
            )
            self.transfer_regions = self._build_hma_transfer_regions(
                self.layer_region_ids, self.region_ids_by_group
            )
            self._local_desc_cumsum = exclusive_cumsum(list(self.region_num_blocks))
            self.compat_hash = self._compute_push_compat_hash()
            self._set_push_handshake_metadata()
            if getattr(self, "_nixl_shutting_down", False):
                self._stop_host_wire_on_shutdown()
                return
            self._start_push_writer()
            return

        active_kv_caches = self._filter_covered_kpool_tail_caches(active_compute_caches)

        if self._is_packed_kv_cache(active_kv_caches):
            self._register_virtual_packed_kv_cache(
                active_kv_caches,
                kv_cache_scales=kv_cache_scales,
            )
            self.device_kv_caches = compute_caches
            self._normalize_single_pp_split(self.layer_region_ids)
            self._set_push_handshake_metadata()
            self._start_push_writer()
            return

        reg_kv_caches, self._padded_block_len_by_addr = (
            self._normalize_padded_hma_kv_caches(active_kv_caches)
        )

        # The upstream push wrapper starts its writer before returning.
        # Keep the agent on this thread until our handshake is complete.
        original_pp_size = self.pp_size
        self.pp_size = 1
        try:
            NixlBaseConnectorWorker.register_kv_caches(self, reg_kv_caches)
        finally:
            self.pp_size = original_pp_size
        if (
            reg_kv_caches is not active_kv_caches
            and self.transfer_topo is not None
            and self.transfer_topo.tensor_shape is not None
        ):
            for layer_name, reg_cache in reg_kv_caches.items():
                orig_cache = active_kv_caches.get(layer_name)
                if (
                    orig_cache is not None
                    and reg_cache is not orig_cache
                    and tuple(reg_cache.shape) == tuple(self.transfer_topo.tensor_shape)
                ):
                    self.transfer_topo.tensor_shape = orig_cache.shape
                    break
        if self._padded_block_len_by_addr:
            self._apply_padded_hma_block_lens(
                self.kv_caches_base_addr[self.engine_id][self.tp_rank]
            )
        self._append_deferred_padded_hma_regions()
        if self._mixed_mem_types:
            raise NotImplementedError(
                "NixlPushConnector does not support mixed-memory KV caches"
            )

        self.device_kv_caches = compute_caches
        self.layer_region_ids = getattr(
            self, "layer_region_ids", None
        ) or self._build_layer_region_ids_from_kv_caches(active_kv_caches)
        self._append_hybrid_compressed_scale_regions(
            active_kv_caches, kv_cache_scales=kv_cache_scales
        )
        self._normalize_single_pp_split(self.layer_region_ids)
        self.region_ids_by_group = self._build_region_ids_by_group(
            self.layer_region_ids
        )
        self.transfer_regions = self._build_hma_transfer_regions(
            self.layer_region_ids, self.region_ids_by_group
        )
        xfer_indices = getattr(self, "_transfer_layer_region_indices", ())
        if xfer_indices and len(self.transfer_regions) == self.num_regions:
            layer_offsets = exclusive_cumsum(
                [self.region_num_blocks[i] for i in xfer_indices]
            )
            region_offsets = np.zeros(len(self.transfer_regions), dtype=np.int64)
            seen_rids: set[int] = set()
            for pos, rid in enumerate(xfer_indices):
                if rid not in seen_rids and rid < len(region_offsets):
                    region_offsets[rid] = layer_offsets[pos]
                    seen_rids.add(rid)
            self._local_desc_cumsum = region_offsets
        else:
            self._local_desc_cumsum = exclusive_cumsum(
                [
                    region.num_blocks or self.num_blocks
                    for region in self.transfer_regions
                ]
            )
        self.compat_hash = self._compute_push_compat_hash()
        self._set_push_handshake_metadata()
        self._start_push_writer()


def _sharded_attention_group_idx(
    group_spec_types: tuple[type[Any], ...] | list[type[Any]],
) -> int | None:
    for idx, spec_type in enumerate(group_spec_types):
        if _is_attention_spec(spec_type) and not issubclass(
            spec_type, (MLAAttentionSpec, SlidingWindowMLASpec)
        ):
            return idx
    return next(
        (
            idx
            for idx, spec_type in enumerate(group_spec_types)
            if _is_attention_spec(spec_type)
        ),
        None,
    )


def resolve_mamba_aux_sizes(worker: Any) -> tuple[int, ...]:
    cached = getattr(worker, "_mamba_aux_sizes", None)
    if cached is not None:
        return cached
    if not getattr(worker, "_has_mamba", False):
        return ()
    layer_specs = getattr(worker, "_layer_specs", None)
    if not layer_specs:
        return ()
    is_csa = bool(getattr(worker, "_is_csa_linear", False))
    aux_sizes: tuple[int, ...] | None = None
    for spec in layer_specs.values():
        if not isinstance(spec, MambaSpec) or (is_csa and spec.tp_replicated):
            continue
        spec_aux = (
            tuple(
                int(np.prod(shape, dtype=np.int64)) * get_dtype_size(dtype)
                for shape, dtype in zip(spec.shapes[2:], spec.dtypes[2:], strict=True)
            )
            if len(spec.shapes) > 2
            else ()
        )
        if aux_sizes is None:
            aux_sizes = spec_aux
        elif spec_aux != aux_sizes:
            raise ValueError(
                "Mamba groups must share identical auxiliary state layouts "
                f"for NIXL Push, got {aux_sizes} and {spec_aux}."
            )
    resolved = aux_sizes or ()
    worker._mamba_aux_sizes = resolved
    return resolved
