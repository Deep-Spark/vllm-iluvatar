# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Lean worker mixin composing registration, xfer planning, and single-owner IO."""

from __future__ import annotations

import queue
import threading
from collections import defaultdict
from types import SimpleNamespace
from typing import Any

import numpy as np
import torch
from vllm import envs
from vllm.distributed.kv_transfer.kv_connector.utils import (
    kv_postprocess_blksize_and_layout_on_receive,
    kv_postprocess_blksize_on_receive,
    kv_postprocess_layout_on_receive,
)
from vllm.distributed.kv_transfer.kv_connector.v1.nixl.metadata import (
    compute_nixl_compatibility_hash,
)
from vllm.distributed.parallel_state import get_pp_group
from vllm.logger import init_logger
from vllm.utils.torch_utils import async_tensor_h2d
from vllm.v1.kv_cache_interface import FullAttentionSpec

from vllm_iluvatar import envs as ilu_envs

from ..ilu_nixl_common.dsv41 import (
    resolve_compat_format_factors,
    resolve_dsv41_layout,
    validate_decode_pp_split,
)
from ..ilu_nixl_common.fp8_zero import (
    zero_cache_block_tail,
)
from ..ilu_nixl_common.fp8_zero import (
    zero_cache_rows as _zero_cache_rows,
)
from ..ilu_nixl_common.types import (
    HmaTransferRoute as _HmaTransferRoute,
)
from ..ilu_nixl_common.types import (
    RegionPairing,
)
from ..ilu_nixl_push.progress import ucx_progress
from .fp8_layout import use_fp8_ds_mla_wire_staging
from .io_actor_mixin import IluNixlIoActorMixin, _IluCompletionBatch
from .metadata import IluNixlTransferRegion
from .pp_utils import infer_pp_split
from .registration_mixin import (
    _SEMANTIC_COMPAT_BACKEND,
    IluNixlRegistrationMixin,
)
from .stats import IluNixlKVConnectorStats
from .xfer_plan_mixin import IluNixlXferPlanMixin, _CompiledDescBucket
from .zmq_compat import zmq_ctx

logger = init_logger(__name__)


class IluNixlWorkerMixin(
    IluNixlRegistrationMixin,
    IluNixlXferPlanMixin,
    IluNixlIoActorMixin,
):
    """Composable PP/HMA/DSv4.1 NIXL worker mixin."""

    def __init__(self, *args, **kwargs):
        vllm_config = args[0] if args else kwargs.get("vllm_config")
        kv_cache_config = args[2] if len(args) > 2 else kwargs.get("kv_cache_config")
        parallel_config = getattr(vllm_config, "parallel_config", None)
        original_pp_size = getattr(parallel_config, "pipeline_parallel_size", 1)

        is_pp = original_pp_size > 1
        is_consumer = (
            vllm_config is not None
            and getattr(vllm_config, "kv_transfer_config", None) is not None
            and vllm_config.kv_transfer_config.kv_role == "kv_consumer"
        )
        requires_hma = (
            vllm_config is not None
            and kv_cache_config is not None
            and not vllm_config.scheduler_config.disable_hybrid_kv_cache_manager
            and any(
                not isinstance(group.kv_cache_spec, FullAttentionSpec)
                for group in getattr(
                    kv_cache_config,
                    "transfer_groups",
                    kv_cache_config.kv_cache_groups,
                )
            )
        )
        # Upstream rejects consumer PP>1 and PP+HMA during construction/registration;
        # mask PP temporarily around upstream __init__ / register_kv_caches.
        mask_pp_during_init = is_pp and (is_consumer or requires_hma)
        self._mask_pp_during_register = is_pp and requires_hma

        if mask_pp_during_init:
            try:
                parallel_config.pipeline_parallel_size = 1
            except Exception:
                object.__setattr__(parallel_config, "pipeline_parallel_size", 1)
        kv_cfg = getattr(vllm_config, "kv_transfer_config", None)
        use_device_map = bool((ilu_envs.VLLM_ILU_NIXL_DEVICE_MAPPING or "").strip())
        try:
            if use_device_map:
                with ucx_progress(kv_cfg):
                    super().__init__(*args, **kwargs)
            else:
                super().__init__(*args, **kwargs)
        finally:
            if mask_pp_during_init:
                try:
                    parallel_config.pipeline_parallel_size = original_pp_size
                except Exception:
                    object.__setattr__(
                        parallel_config, "pipeline_parallel_size", original_pp_size
                    )
        if mask_pp_during_init:
            self.pp_size = original_pp_size

        # Upstream NixlBaseConnectorWorker unwraps UniformTypeKVCacheSpecs into
        # per-layer specs; restore HMA when all unwrapped specs subclass
        # FullAttentionSpec (e.g. GLM-5.3 / DeepSeek-V3.2 main MLA + indexer).
        if requires_hma and not getattr(self, "_is_hma_required", False):
            self._is_hma_required = True

        if hasattr(self, "xfer_stats") and not isinstance(
            self.xfer_stats, IluNixlKVConnectorStats
        ):
            self.xfer_stats = IluNixlKVConnectorStats()

        self.dsv41_layout = resolve_dsv41_layout(vllm_config)
        validate_decode_pp_split(vllm_config, self.dsv41_layout)
        self.fp8_wire_staging_enabled = use_fp8_ds_mla_wire_staging(vllm_config)
        self.fp8_wire_staging = None
        self.compute_device_kv_caches: dict[str, torch.Tensor] = {}
        self._virtual_packed_regions = False
        self._empty_producer_rank = False
        self._skipped_layers: list[str] = []
        self._semantic_region_engines: set[str] = set()

        pp_group = get_pp_group()
        self.pp_rank = pp_group.rank_in_group
        self.pp_world_size = pp_group.world_size
        self.pp_split = envs.VLLM_PP_LAYER_PARTITION or infer_pp_split(self.vllm_config)
        assert len(self.pp_split.split(",")) == self.pp_world_size, (
            "PP split count must equal pp_size"
        )

        self.layer_region_ids: dict[str, list[int]] = {}
        self.region_ids_by_group: list[np.ndarray] = []
        self.transfer_regions: list[IluNixlTransferRegion] = []
        self.region_pairings: dict[str, dict[int, list[RegionPairing]]] = {}
        self._local_desc_cumsum: np.ndarray | None = None
        self._remote_desc_cumsum: dict[str, dict[int, np.ndarray]] = {}
        self._remote_kv_layer_end_by_engine: dict[str, int | None] = {}
        self._remote_supports_block_starts: dict[str, bool] = {}
        self._remote_supports_structured_notif: dict[str, bool] = {}
        self._inactive_remote_keys: dict[str, set[int]] = {}
        self.local_region_ids_by_group: dict[str, dict[int, list[np.ndarray]]] = {}
        self.remote_region_ids_by_group: dict[str, dict[int, list[np.ndarray]]] = {}
        self._mamba_hma_routes: dict[str, dict[int, list[_HmaTransferRoute]]] = {}
        self._remote_fa_num_regions: dict[str, dict[int, int]] = {}
        self._selected_ssm_remote_region_ids: dict[str, dict[int, list[int]]] = {}
        self._remote_pp_size_by_engine: dict[str, int] = {}
        self._remote_pp_split_by_engine: dict[str, str] = {}
        self._compiled_desc_buckets: dict[
            str, dict[int, list[_CompiledDescBucket]]
        ] = {}
        self._pending_heartbeats_by_engine: dict[str, set[str]] = defaultdict(set)
        self._handshake_payload_cache: dict[tuple[str, int, int], bytes] = {}
        self._active_sessions = {}
        self._draining_sessions = []
        self._engine_generations = {}
        self._send_lease_started_at: dict[str, float] = {}

        transfer_cfg = getattr(vllm_config, "kv_transfer_config", None)
        get_extra = getattr(transfer_cfg, "get_from_extra_config", None)
        self._consumer_disconnect_grace = float(
            30.0 if get_extra is None else get_extra("consumer_disconnect_grace", 30.0)
        )
        decoder_ttl = (
            480 if get_extra is None else get_extra("decoder_kv_blocks_ttl", 480)
        )
        recv_timeout_raw = (
            decoder_ttl
            if get_extra is None
            else get_extra("recv_timeout", get_extra("pull_recv_timeout", decoder_ttl))
        )
        self._recv_timeout: float = float(recv_timeout_raw)
        self._recv_deadlines: dict[str, float] = {}
        io_thread_cfg = (
            True if get_extra is None else get_extra("enable_ilu_io_thread", True)
        )
        if ilu_envs.is_set("VLLM_ILU_NIXL_IO_THREAD"):
            io_enabled = ilu_envs.VLLM_ILU_NIXL_IO_THREAD
        else:
            io_enabled = str(io_thread_cfg).lower() not in ("0", "false", "no")
        self._io_thread_enabled = (
            io_enabled and getattr(self, "nixl_wrapper", None) is not None
        )
        poll_ms_raw = (
            0.5 if get_extra is None else get_extra("ilu_io_poll_interval_ms", 0.5)
        )
        self._io_poll_interval_s = max(0.0001, float(poll_ms_raw) / 1000.0)
        self._io_idle_timeout_s = 0.01
        self._io_inbox: queue.SimpleQueue[Any] = queue.SimpleQueue()
        self._io_wake_event = threading.Event()
        self._io_stop_event = threading.Event()
        self._io_completion_outbox: queue.SimpleQueue[_IluCompletionBatch] = (
            queue.SimpleQueue()
        )
        self._io_pending_reqs_by_engine: dict[str, list[tuple[str, Any]]] = defaultdict(
            list
        )
        self._io_thread: threading.Thread | None = None
        self._io_thread_started = False
        self._io_shutdown_lock = threading.Lock()

        if self.fp8_wire_staging_enabled and getattr(self, "use_host_buffer", False):
            raise ValueError(
                "IluNixl FP8 DS MLA wire staging is incompatible with use_host_buffer"
            )
        if (
            self.fp8_wire_staging_enabled
            and getattr(self.vllm_config, "speculative_config", None) is not None
        ):
            raise ValueError(
                "IluNixl FP8 DS MLA wire staging does not support speculative "
                "prefill-side execution"
            )

    def post_process_device_kv_on_receive(
        self,
        block_size_ratio: int,
        block_ids_list: list[tuple[list[int], int]],
        convert: bool = True,
    ) -> None:
        """Zero untransferred KV tails without an FP8 ``index_fill_``.

        [ILU override] ``post_process_device_kv_on_receive`` — delta: convert
        still calls community ``kv_postprocess_*``; stale tails use
        ``zero_cache_rows`` / ``zero_cache_block_tail`` because CoreX has no
        E4M3 ``index_fill_``. Do not patch ``torch.Tensor`` process-wide.
        """
        if len(self.device_kv_caches) == 0:
            return
        assert block_size_ratio >= 1, "Only nP < nD supported currently."
        assert self.transfer_topo is not None
        if not convert:
            logger.debug(
                "Post-processing device kv cache on receive by zeroing "
                "untransferred blocks."
            )
        elif self.enable_permute_local_kv and block_size_ratio > 1:
            logger.debug(
                "Post-processing device kv cache on receive by converting "
                "block_size with %sx bigger and permuting layout from HND"
                " to NHD.",
                block_size_ratio,
            )
        elif self.enable_permute_local_kv:
            logger.debug(
                "Post-processing device kv cache on receive by permuting layout"
                "from HND to NHD."
            )
        else:
            logger.debug(
                "Post-processing device kv cache on receive by converting "
                "block_size with %sx bigger.",
                block_size_ratio,
            )
        attn_caches = self._attention_kv_caches
        device = attn_caches[0].device
        for block_ids, covered_sub_blocks in block_ids_list:
            covered_blocks, sub_blocks_in_last = divmod(
                covered_sub_blocks, block_size_ratio
            )
            first_stale = covered_blocks + (1 if sub_blocks_in_last else 0)
            has_stale = first_stale < len(block_ids)
            indices = None
            if convert or has_stale:
                indices = async_tensor_h2d(block_ids, device, torch.long)
            if convert:
                for cache in attn_caches:
                    if self.enable_permute_local_kv and block_size_ratio > 1:
                        kv_postprocess_blksize_and_layout_on_receive(
                            cache, indices, block_size_ratio
                        )
                    elif self.enable_permute_local_kv:
                        kv_postprocess_layout_on_receive(cache, indices)
                    else:
                        kv_postprocess_blksize_on_receive(
                            cache, indices, block_size_ratio
                        )
            if sub_blocks_in_last:
                last_block_id = block_ids[covered_blocks]
                for cache in attn_caches:
                    sub_block_tokens = cache.shape[1] // block_size_ratio
                    zero_from = sub_blocks_in_last * sub_block_tokens
                    zero_cache_block_tail(cache, last_block_id, zero_from)
            if has_stale:
                assert indices is not None
                stale_ids = indices[first_stale:]
                for cache in attn_caches:
                    _zero_cache_rows(cache, stale_ids)

    def _compute_compatibility_hash(
        self, _cross_layers_blocks: bool | None = None
    ) -> str:
        wire_staging = getattr(self, "fp8_wire_staging_enabled", False)
        # Wire staging exposes FP8 DS MLA pages to D; omit P-only compressed
        # / split-indexer factors so the hash matches D's native fp8 layout.
        extra = resolve_compat_format_factors(
            getattr(self, "vllm_config", None), hetero_enabled=wire_staging
        )
        backend = (
            _SEMANTIC_COMPAT_BACKEND
            if not extra
            else _SEMANTIC_COMPAT_BACKEND
            + ":"
            + ",".join(f"{k}={v}" for k, v in sorted(extra.items()))
        )
        cfg = self.vllm_config
        spec_cfg = getattr(cfg, "speculative_config", None)
        spec_method = getattr(spec_cfg, "method", None)
        # DSpark runs only on D (no draft KV transferred) and IluNixl skips
        # MTP layers during KV registration, so exclude them from the hash to
        # allow asymmetric P (no spec) <-> D (dspark/mtp) handshakes.
        strip_spec = spec_cfg is not None and spec_method in ("dspark", "mtp")
        if (wire_staging and hasattr(cfg, "cache_config")) or strip_spec:
            cache_cfg = getattr(cfg, "cache_config", None)
            if wire_staging and cache_cfg is not None:
                cache_cfg = SimpleNamespace(
                    cache_dtype="fp8_ds_mla",
                    block_size=getattr(cache_cfg, "block_size", None),
                )
            cfg = SimpleNamespace(
                model_config=getattr(cfg, "model_config", None),
                cache_config=cache_cfg,
                scheduler_config=getattr(cfg, "scheduler_config", None),
                speculative_config=None if (wire_staging or strip_spec) else spec_cfg,
            )
        mode = getattr(self, "_TRANSFER_MODE", "pull")
        try:
            return compute_nixl_compatibility_hash(cfg, backend, transfer_mode=mode)
        except TypeError:
            return compute_nixl_compatibility_hash(
                cfg, backend, bool(_cross_layers_blocks)
            )


__all__ = [
    "IluNixlWorkerMixin",
    "RegionPairing",
    "_CompiledDescBucket",
    "_HmaTransferRoute",
    "_IluCompletionBatch",
    "compute_nixl_compatibility_hash",
    "get_pp_group",
    "zmq_ctx",
]
