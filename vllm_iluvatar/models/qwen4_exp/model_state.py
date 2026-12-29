# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Model-Runner-V2 ``ModelState`` for Qwen3.8-Flash-Next (``qwen4_exp``).

Qwen4Exp carries the PLE n-gram token history and the partial sum of the QSA
compression group as per-request state. The PLE dilated-conv window is instead
stored in the padding of a GDN mamba page, so APC can restore it together with
the recurrent GDN state without adding a KV-cache group. This keeps the cache
at three spec buckets (QSA main KV, QSA compressed K, GDN) and therefore five
KV-cache groups, identical whether or not PLE is enabled. See
``LongcatNgramModelState`` in ``vllm/model_executor/models/longcat_flash_ngram.py``
for the upstream n-gram-state precedent.

``MambaHybridModelState`` is the required base (not ``DefaultModelState``): the
36 GDN layers need the ``is_prefilling`` / ``num_accepted_tokens`` plumbing it
provides.
"""

import math
from typing import Any

import torch
import torch.nn as nn
from ixformer.inference.functions.models.qwen3_next import (
    build_mamba_align_layout,
    qwen_mamba_align_advance,
    qwen_mamba_align_postcopy,
    qwen_mamba_align_precopy,
)
from vllm.config import VllmConfig
from vllm.config.compilation import CUDAGraphMode
from vllm.distributed import get_pp_group
from vllm.logger import init_logger
from vllm.model_executor.layers.mamba.mamba_utils import (
    get_conv_copy_spec,
    is_conv_state_dim_first,
)
from vllm.v1.attention.backends.utils import (
    NULL_BLOCK_ID,
    mamba_get_block_table_tensor,
)
from vllm.v1.core.sched.output import NewRequestData
from vllm.v1.kv_cache_interface import (
    KVCacheConfig,
    MambaSpec,
    UniformTypeKVCacheSpecs,
)
from vllm.v1.worker.gpu.input_batch import InputBatch
from vllm.v1.worker.gpu.mm.encoder_cache import EncoderCache
from vllm.v1.worker.gpu.model_states.mamba_hybrid import MambaHybridModelState
from vllm.v1.worker.gpu.states import RequestState
from vllm.v1.worker.utils import AttentionGroup

from vllm_iluvatar.distributed.kv_transfer.kv_connector.v1.ilu_nixl_common.pd_handoff import (
    pd_endpoint_satisfies_requirements,
)

from .indexer import QSAPoolCarry
from .ple_utils import (
    assign_gdn_host_layer_ids,
    is_kv_producer_only,
    ixformer_supports_req_indexed_block_table,
    qsa_carry_window_state_shape,
    resolve_num_speculative_tokens,
)

logger = init_logger(__name__)


class Qwen4ExpModelState(MambaHybridModelState):
    def __init__(
        self,
        vllm_config: VllmConfig,
        model: nn.Module,
        encoder_cache: EncoderCache | None,
        device: torch.device,
    ) -> None:
        super().__init__(vllm_config, model, encoder_cache, device)

        # A custom PP stage with zero local Mamba/GDN layers has no Mamba KV
        # groups; disable align mode so neither prepare_attn nor preprocess
        # calls upstream get_mamba_groups() (which asserts > 0 groups).
        if self._align_mode and not any(
            hasattr(m, "get_state_shape") and hasattr(m, "get_state_dtype")
            for m in model.modules()
        ):
            self._align_mode = False

        self._logged_kv_cache_layout = False
        self._align_layout = None
        self._align_layout_checked = False
        self._align_block_size = 0
        self._persistent_block_tables: tuple[torch.Tensor, ...] | None = None
        self._raw_input_ids_buf: torch.Tensor | None = None
        self._apc = bool(vllm_config.cache_config.enable_prefix_caching)
        # PD decode admits a request whose prompt KV was transferred from the
        # prefiller, so num_computed_tokens is already nonzero while prefix
        # caching may be off. Only Push/Mooncake consumers carry sub-group QSA
        # tail state in GDN aux pages; Pull PD relies on group-aligned handoff.
        self._pd_kv = pd_endpoint_satisfies_requirements(vllm_config)
        kv_cfg = getattr(vllm_config, "kv_transfer_config", None)
        self._pd_qsa_carry_consumer = bool(
            qsa_carry_window_state_shape(vllm_config) is not None
            and getattr(kv_cfg, "is_kv_consumer", False)
        )
        self._compress_ratio = int(
            vllm_config.model_config.hf_text_config.indexer_compress_ratio
        )
        # _QSAStateCache checks this at model construction, where block_size can
        # still be the default; Platform.update_block_size_for_backend only
        # settles it afterwards, so re-check the final value. A resume is only
        # group-aligned if the scheduler block holds whole compression groups.
        assert self.cache_config.block_size % self._compress_ratio == 0, (
            f"Qwen4Exp needs block_size divisible by the QSA compression ratio, "
            f"got block_size={self.cache_config.block_size} "
            f"compress_ratio={self._compress_ratio}"
        )
        self._qsa_indexers: tuple[Any, ...] = ()
        self._qsa_host_group_ids: tuple[int, ...] | None = None
        self._pending_qsa_restore_num_computed: dict[int, int] = {}
        self.qsa_carry = self._init_qsa_carry(model)
        # FULL graph replay does not call model(); capture-time tensor addresses
        # are replayed directly. Stage every per-step model input in storage
        # owned for the lifetime of this ModelState.
        self._state_indices_buf = torch.full(
            (self.max_num_reqs,), -1, dtype=torch.int32, device=device
        )
        self.ple_layers = _find_ple_layers(model)
        self.ple = self.ple_layers[0] if self.ple_layers else None
        self._ple_start_buf = torch.zeros(
            self.max_num_reqs, device=self.device, dtype=torch.long
        )
        self._ple_state_indices_ready = False
        if self.ple is None:
            logger.info_once(
                "Qwen4ExpModelState active (PLE disabled: ple_layer_ids is empty)."
            )
            return

        text_config = vllm_config.model_config.hf_text_config
        self.ngram_ctx_len = max(int(text_config.ngram_size) - 1, 0)
        self.ngram_eos_token_id = int(self.ple.ple_embedding.eos_token_id)
        self._query_start_loc_buf = torch.zeros(
            self.max_num_reqs + 1, dtype=torch.int32, device=device
        )
        pp_size = int(
            getattr(
                getattr(vllm_config, "parallel_config", None),
                "pipeline_parallel_size",
                1,
            )
            or 1
        )
        if pp_size > 1 and not get_pp_group().is_first_rank:
            # Non-first PP ranks have model_inputs["input_ids"] blanked by the
            # runner. Own a persistent GPU buffer so FULL CUDA Graph capture and
            # replay read live tokens from the exact captured address.
            max_tokens = max(
                int(getattr(self, "max_num_tokens", 0) or 0),
                int(vllm_config.scheduler_config.max_num_batched_tokens),
                int(vllm_config.compilation_config.max_cudagraph_capture_size or 0),
            )
            self._raw_input_ids_buf = torch.zeros(
                max_tokens, dtype=torch.int32, device=device
            )
        self._ngram_ctx_buf = torch.full(
            (self.max_num_reqs, self.ngram_ctx_len),
            self.ngram_eos_token_id,
            dtype=torch.int32,
            device=device,
        )
        self._ple_has_initial_state_buf = torch.zeros(
            self.max_num_reqs, dtype=torch.uint8, device=device
        )
        # Rows are dense PLE-host rows, not all Mamba groups. This makes the
        # buffer size knowable before KV groups are initialized for capture.
        shape = (len(self.ple_layers), self.max_num_reqs)
        num_spec = resolve_num_speculative_tokens(vllm_config)
        if self._align_mode and num_spec:
            shape += (1 + num_spec,)
        self._ple_idx_buf = torch.full(
            shape,
            NULL_BLOCK_ID,
            dtype=torch.int32,
            device=device,
        )
        self._ple_group_ids: tuple[int, ...] | None = None
        # Signed offsets relative to the first token of this step.
        self._ngram_col_offsets = torch.arange(
            -self.ngram_ctx_len, 0, dtype=torch.long, device=device
        )
        logger.info_once(
            "Qwen4ExpModelState active (PLE enabled: %d GDN-page window(s), "
            "ngram_ctx_len=%d).",
            len(self.ple_layers),
            self.ngram_ctx_len,
        )

    def _init_qsa_carry(self, model: nn.Module) -> "QSAPoolCarry | None":
        """Give every QSA indexer its row block of the shared group accumulator."""
        indexers = [
            module
            for module in model.modules()
            if type(module).__name__ == "QSAIndexer"
        ]
        # The MTP drafter is loaded before this state is built, but it is not
        # a child of the target module. Its attention owner sits in the static
        # forward context; share this carry so the draft indexer sees the
        # state_indices the target forward writes on the same object.
        seen = {id(module) for module in indexers}
        static_context = self.vllm_config.compilation_config.static_forward_context
        for module in static_context.values():
            indexer = getattr(module, "indexer", None)
            if type(indexer).__name__ == "QSAIndexer" and id(indexer) not in seen:
                indexers.append(indexer)
                seen.add(id(indexer))
        if not indexers:
            return None
        indexers.sort(
            key=lambda idx: (int(idx.layer_id), str(getattr(idx, "prefix", "")))
        )
        head_dims = {int(indexer.index_head_dim) for indexer in indexers}
        assert len(head_dims) == 1, (
            f"Qwen4Exp QSA layers must share one indexer head dim, got {head_dims}"
        )
        depth = resolve_num_speculative_tokens(self.vllm_config)
        head_dim = head_dims.pop()
        has_qsa_window = qsa_carry_window_state_shape(self.vllm_config) is not None
        kv_transfer_cfg = getattr(self.vllm_config, "kv_transfer_config", None)
        is_producer = bool(
            has_qsa_window and getattr(kv_transfer_cfg, "is_kv_producer", False)
        )
        if has_qsa_window:
            gdn_hosts = sorted(
                (
                    module
                    for module in model.modules()
                    if getattr(module, "qsa_carry_shape", None) is not None
                ),
                key=lambda module: int(module.layer_idx),
            )
            gdn_by_idx = {int(module.layer_idx): module for module in gdn_hosts}
            text_config = self.vllm_config.model_config.hf_text_config
            layer_types = getattr(text_config, "layer_types", None)
            if layer_types:
                gdn_global = [
                    i for i, t in enumerate(layer_types) if t == "linear_attention"
                ]
                qsa_global = [
                    i
                    for i, t in enumerate(layer_types)
                    if t == "full_attention"
                    and getattr(text_config, "indexer_n_heads", None) is not None
                ]
                local_extra = [
                    int(idx.layer_id)
                    for idx in indexers
                    if int(idx.layer_id) not in qsa_global
                ]
                host_map = assign_gdn_host_layer_ids(
                    qsa_global + local_extra, gdn_global, prefer_same=False
                )
            else:
                host_map = assign_gdn_host_layer_ids(
                    [int(idx.layer_id) for idx in indexers],
                    gdn_by_idx.keys(),
                    prefer_same=False,
                )
            for indexer in indexers:
                layer_id = int(indexer.layer_id)
                host_id = host_map[layer_id]
                host = gdn_by_idx.get(host_id)
                if host is None:
                    raise ValueError(
                        f"Qwen4Exp QSA layer {layer_id} requires canonical GDN "
                        f"host layer {host_id} on the same PP rank "
                        f"(local GDN layers: {sorted(gdn_by_idx)}). "
                        "Adjust VLLM_PP_LAYER_PARTITION."
                    )
                indexer.state_host = host
                host.hosts_qsa_carry = True
        self._qsa_indexers = tuple(indexers)

        carry = QSAPoolCarry(
            acc=torch.zeros(
                (len(indexers), self.max_num_reqs, head_dim),
                dtype=torch.float32,
                device=self.device,
            ),
            raw_history=torch.zeros(
                (
                    len(indexers),
                    self.max_num_reqs,
                    self._compress_ratio + depth,
                    head_dim,
                ),
                device=self.device,
                dtype=torch.bfloat16,
            )
            if depth
            else None,
            state_indices_buf=torch.full(
                (self.max_num_reqs,),
                -1,
                dtype=torch.int32,
                device=self.device,
            ),
            host_block_ids=torch.full(
                (len(indexers), self.max_num_reqs),
                NULL_BLOCK_ID,
                dtype=torch.int32,
                device=self.device,
            )
            if is_producer
            else None,
        )
        for row, indexer in enumerate(indexers):
            indexer.pool_carry = carry
            indexer.pool_row = row
        for module in model.modules():
            if type(module).__name__ == "Qwen4ExpModel":
                module.qsa_pool_carry = carry
        logger.info_once(
            "Qwen4ExpModelState QSA group accumulator: %s float32.",
            tuple(carry.acc.shape),
        )
        return carry

    def add_request(self, req_index: int, new_req_data: NewRequestData) -> None:
        super().add_request(req_index, new_req_data)
        pending = getattr(self, "_pending_qsa_restore_num_computed", None)
        if pending is not None:
            pending.pop(req_index, None)
        if self.qsa_carry is not None:
            self.qsa_carry.acc[:, req_index].zero_()
            if self.qsa_carry.raw_history is not None:
                self.qsa_carry.raw_history[:, req_index].zero_()
        num_computed = new_req_data.num_computed_tokens
        if num_computed:
            if not self._apc and not getattr(self, "_pd_kv", False):
                raise RuntimeError(
                    "Qwen4Exp nonzero resume requires prefix caching or a "
                    "PD KV connector"
                )
            if num_computed % self._compress_ratio != 0:
                if not getattr(self, "_pd_qsa_carry_consumer", False):
                    raise RuntimeError(
                        "Qwen4Exp QSA resume needs a compression-group boundary, "
                        f"got num_computed_tokens={num_computed} with "
                        f"compress_ratio={self._compress_ratio}"
                    )
                if pending is None:
                    pending = {}
                    self._pending_qsa_restore_num_computed = pending
                pending[req_index] = int(num_computed)

    def preprocess_state(
        self,
        input_batch: InputBatch,
        block_tables: tuple[torch.Tensor, ...],
        kv_cache_config: KVCacheConfig,
        num_computed_tokens: torch.Tensor,
    ) -> None:
        """Advance the align state column and migrate state across blocks.

        Same contract as the base implementation, implemented exclusively by
        ixformer CUDA ops on CoreX30.
        """
        self._log_kv_cache_layout_once(kv_cache_config)
        num_reqs = input_batch.num_reqs
        if num_reqs > 0:
            pending = getattr(self, "_pending_qsa_restore_num_computed", None)
            if pending:
                self._restore_pending_qsa_carry(
                    input_batch, block_tables, kv_cache_config
                )
            carry = getattr(self, "qsa_carry", None)
            if carry is not None and carry.host_block_ids is not None:
                self._gather_qsa_host_block_ids(
                    input_batch, block_tables, kv_cache_config
                )
        if self.ple is not None:
            self._gather_ple_state_indices(input_batch, block_tables, kv_cache_config)
            self._ple_state_indices_ready = True
        if not self._align_mode or num_reqs == 0:
            return
        layout = self._ensure_align_layout(kv_cache_config, block_tables)
        if layout is None:
            return

        # Both ops run every step: they fast-exit per request when the row did
        # not cross a block boundary, which is cheaper than the async-D2H of the
        # real num_computed that skipping the launch would need.
        qwen_mamba_align_advance(
            input_batch.idx_mapping,
            self._mamba_state_idx_gpu,
            num_computed_tokens,
            input_batch.query_start_loc,
            self.num_accepted_tokens_gpu,
            self._mamba_src_col_gpu,
            self._mamba_src_off_gpu,
            num_reqs,
            self._align_block_size,
            backend="ixformer_native",
        )
        qwen_mamba_align_precopy(
            layout,
            self._mamba_state_idx_gpu,
            self._mamba_src_col_gpu,
            self._mamba_src_off_gpu,
            input_batch.idx_mapping,
            num_reqs,
            backend="ixformer_native",
        )

    def bind_persistent_block_tables(self, block_tables_mgr: Any) -> None:
        """Attach persistent req-indexed GPU block tables for PP > 1 align."""
        raw_tables = getattr(block_tables_mgr, "block_tables", None)
        if raw_tables is None:
            return
        self._persistent_block_tables = tuple(bt.gpu for bt in raw_tables)

    def postprocess_state(
        self,
        idx_mapping: torch.Tensor,
        num_sampled: torch.Tensor | int,
        num_computed_tokens: torch.Tensor | None = None,
    ) -> None:
        """Save the running state to the block-aligned position after sampling.

        Passing ``num_computed_tokens=None`` down suppresses the base class's
        Triton align post-copy (its only use of that argument) while keeping
        its accepted-token bookkeeping; the copy then runs through ixformer.
        """
        layout = self._align_layout
        if layout is None or num_computed_tokens is None:
            super().postprocess_state(idx_mapping, num_sampled, num_computed_tokens)
            return
        super().postprocess_state(idx_mapping, num_sampled, None)

        num_reqs = idx_mapping.shape[0]
        if num_reqs == 0:
            return
        pp_size = getattr(
            getattr(self.vllm_config, "parallel_config", None),
            "pipeline_parallel_size",
            1,
        )
        if pp_size > 1 and not getattr(layout, "req_indexed_block_table", False):
            # Legacy ixformer (no req_indexed_block_table): _verify_supported_config
            # blocks non-producer-only PP>1 + align + spec; guard here too so
            # stale batch-indexed input_block_tables are never read when
            # num_accepted > 1 (including kv_role='kv_both').
            if resolve_num_speculative_tokens(
                self.vllm_config
            ) > 0 and not is_kv_producer_only(self.vllm_config):
                raise RuntimeError(
                    "Qwen4Exp PP > 1 align postcopy with speculative decoding "
                    "requires req_indexed_block_table=True and bound persistent "
                    "block tables"
                )
            return
        qwen_mamba_align_postcopy(
            layout,
            self.num_accepted_tokens_gpu,
            self._mamba_state_idx_gpu,
            num_computed_tokens,
            idx_mapping,
            num_reqs,
            self._align_block_size,
            backend="ixformer_native",
        )

    def _ensure_align_layout(
        self,
        kv_cache_config: KVCacheConfig,
        block_tables: tuple[torch.Tensor, ...],
    ):
        """Build the ixformer address tables for the mamba state cache once.

        Mirrors ``MambaSpecDecodeGPUContext.initialize_from_forward_context``:
        the state tensors and the persistent block tables have stable
        ``data_ptr()`` for the engine's lifetime, so the tables are captured on
        the first real batch and reused every step. Under ``PP > 1``, when the
        installed ixformer supports ``req_indexed_block_table=True``, the
        layout binds the persistent request-indexed ``block_tables[gid].gpu``
        so deferred postcopy across intervening microbatches remains exact.
        """
        if self._align_layout is not None:
            return self._align_layout
        if self._align_layout_checked:
            return None
        if not _has_mamba_groups(kv_cache_config):
            self._align_layout_checked = True
            self._align_mode = False
            return None
        mamba_group_ids, mamba_spec = self._get_mamba_group_info(kv_cache_config)
        states, groups, is_conv = collect_mamba_states(
            kv_cache_config,
            mamba_group_ids,
            self.model.get_mamba_state_copy_func(),
            self.vllm_config.compilation_config.static_forward_context,
        )
        if not states:
            self._align_layout_checked = True
            return None
        pp_size = getattr(
            getattr(self.vllm_config, "parallel_config", None),
            "pipeline_parallel_size",
            1,
        )
        needs_req_indexed = (
            pp_size > 1
            and resolve_num_speculative_tokens(self.vllm_config) > 0
            and not is_kv_producer_only(self.vllm_config)
        )
        if needs_req_indexed and (
            self._persistent_block_tables is None
            or not ixformer_supports_req_indexed_block_table()
        ):
            raise RuntimeError(
                "Qwen4Exp PP > 1 with mamba_cache_mode='align' and speculative "
                "decoding requires req_indexed_block_table=True and bound "
                "persistent block tables"
            )
        use_req_indexed = (
            pp_size > 1
            and self._persistent_block_tables is not None
            and ixformer_supports_req_indexed_block_table()
        )
        if use_req_indexed:
            assert self._persistent_block_tables is not None
            align_tables = [
                self._persistent_block_tables[group_id] for group_id in mamba_group_ids
            ]
            self._align_layout = build_mamba_align_layout(
                states,
                groups,
                is_conv,
                align_tables,
                is_conv_state_dim_first(),
                req_indexed_block_table=True,
            )
        else:
            self._align_layout = build_mamba_align_layout(
                states,
                groups,
                is_conv,
                [block_tables[group_id] for group_id in mamba_group_ids],
                is_conv_state_dim_first(),
            )
        self._align_block_size = mamba_spec.block_size
        logger.info_once(
            "Qwen4Exp mamba align via ixformer: %d states over %d groups, "
            "conv_state_dim_first=%s, req_indexed_block_table=%s.",
            len(states),
            len(mamba_group_ids),
            is_conv_state_dim_first(),
            use_req_indexed,
        )
        return self._align_layout

    def _ensure_qsa_host_group_ids(
        self, kv_cache_config: KVCacheConfig
    ) -> tuple[int, ...]:
        """Bind each QSA indexer's GDN state host to its Mamba KV-cache group id."""
        if self._qsa_host_group_ids is not None:
            return self._qsa_host_group_ids
        layer_to_group_id = {
            layer_name: group_id
            for group_id, group in enumerate(kv_cache_config.kv_cache_groups)
            for layer_name in group.layer_names
        }
        group_ids: list[int] = []
        for indexer in self._qsa_indexers:
            host = getattr(indexer, "state_host", None)
            if host is None or host.prefix not in layer_to_group_id:
                raise RuntimeError(
                    f"QSA carry host {getattr(host, 'prefix', None)!r} is absent "
                    "from KV cache groups"
                )
            group_ids.append(layer_to_group_id[host.prefix])
        self._qsa_host_group_ids = tuple(group_ids)
        return self._qsa_host_group_ids

    def _gather_qsa_host_block_ids(
        self,
        input_batch: InputBatch,
        block_tables: tuple[torch.Tensor, ...],
        kv_cache_config: KVCacheConfig,
    ) -> None:
        """Record each active request slot's current Mamba block id on KV producers."""
        carry = self.qsa_carry
        assert carry is not None and carry.host_block_ids is not None
        num_reqs = input_batch.num_reqs
        group_ids = self._ensure_qsa_host_group_ids(kv_cache_config)
        slots = input_batch.idx_mapping[:num_reqs].to(torch.long)
        pages_by_group: dict[int, torch.Tensor] = {}
        for row, group_id in enumerate(group_ids):
            pages = pages_by_group.get(group_id)
            if pages is None:
                spec = kv_cache_config.kv_cache_groups[group_id].kv_cache_spec
                table = mamba_get_block_table_tensor(
                    block_tables[group_id][:num_reqs],
                    input_batch.seq_lens[:num_reqs],
                    spec,
                    self.cache_config.mamba_cache_mode,
                )
                pages = table[:, 0]
                pages_by_group[group_id] = pages
            carry.host_block_ids[row, slots] = pages

    def _restore_pending_qsa_carry(
        self,
        input_batch: InputBatch,
        block_tables: tuple[torch.Tensor, ...],
        kv_cache_config: KVCacheConfig,
    ) -> None:
        """Unpack transferred GDN-page QSA tail carry into QSAPoolCarry on Decode."""
        carry = self.qsa_carry
        pending = self._pending_qsa_restore_num_computed
        if carry is None or not pending:
            return
        num_reqs = input_batch.num_reqs
        idx_np = getattr(input_batch, "idx_mapping_np", None)
        if idx_np is not None:
            slots_cpu = [int(x) for x in idx_np[:num_reqs]]
        else:
            slots_cpu = [int(x) for x in input_batch.idx_mapping[:num_reqs].tolist()]
        matched: list[tuple[int, int, int]] = []
        for batch_row, slot in enumerate(slots_cpu):
            saved_ncomp = pending.pop(slot, None)
            if saved_ncomp is not None:
                matched.append((batch_row, slot, saved_ncomp))
        if not matched:
            return

        group_ids = self._ensure_qsa_host_group_ids(kv_cache_config)
        batch_rows_t = torch.tensor(
            [m[0] for m in matched], dtype=torch.long, device=self.device
        )
        slots_t = torch.tensor(
            [m[1] for m in matched], dtype=torch.long, device=self.device
        )
        ncomp_t = torch.tensor(
            [m[2] for m in matched], dtype=torch.int32, device=self.device
        )

        blocks_by_group: dict[int, torch.Tensor] = {}
        for row, (indexer, group_id) in enumerate(zip(self._qsa_indexers, group_ids)):
            blocks = blocks_by_group.get(group_id)
            if blocks is None:
                spec = kv_cache_config.kv_cache_groups[group_id].kv_cache_spec
                table = mamba_get_block_table_tensor(
                    block_tables[group_id][batch_rows_t],
                    ncomp_t,
                    spec,
                    self.cache_config.mamba_cache_mode,
                )
                blocks = table[:, 0].to(torch.long)
                blocks_by_group[group_id] = blocks
            host = getattr(indexer, "state_host", None)
            qsa_window = getattr(host, "qsa_carry_window", None)
            if host is None or qsa_window is None:
                raise RuntimeError(
                    "QSA carry restore requires a bound GDN state_host with "
                    f"qsa_carry_window for indexer {getattr(indexer, 'prefix', row)!r}"
                )
            packed = qsa_window[blocks]
            acc_fp32 = (
                packed[:, :2, :]
                .reshape(len(matched), -1)
                .contiguous()
                .view(torch.float32)
            )
            carry.acc[row, slots_t] = acc_fp32
            if carry.raw_history is not None and packed.shape[1] > 2:
                carry.raw_history[row, slots_t] = packed[:, 2:, :]

    def _ensure_ple_group_ids(self, kv_cache_config: KVCacheConfig) -> tuple[int, ...]:
        """Bind each PLE host to a dense row in the persistent index buffer."""

        if self._ple_group_ids is not None:
            return self._ple_group_ids
        layer_to_group_id = {
            layer_name: group_id
            for group_id, group in enumerate(kv_cache_config.kv_cache_groups)
            for layer_name in group.layer_names
        }
        group_ids = []
        for row, ple in enumerate(self.ple_layers):
            host_prefix = ple.state_host.prefix
            if host_prefix not in layer_to_group_id:
                raise RuntimeError(
                    f"PLE state host {host_prefix!r} is absent from KV cache groups"
                )
            ple.state_group_row = row
            group_ids.append(layer_to_group_id[host_prefix])
        self._ple_group_ids = tuple(group_ids)
        return self._ple_group_ids

    def _gather_ple_state_indices(
        self,
        input_batch: InputBatch,
        block_tables: tuple[torch.Tensor, ...],
        kv_cache_config: KVCacheConfig,
    ) -> torch.Tensor:
        """Gather the same current block id used by each GDN mamba group."""

        group_ids = self._ensure_ple_group_ids(kv_cache_config)
        num_reqs = input_batch.num_reqs
        padded_num_reqs = input_batch.num_reqs_after_padding
        out = self._ple_idx_buf[:, :padded_num_reqs]
        out.fill_(NULL_BLOCK_ID)
        for row, group_id in enumerate(group_ids):
            spec = kv_cache_config.kv_cache_groups[group_id].kv_cache_spec
            table = mamba_get_block_table_tensor(
                block_tables[group_id][:num_reqs],
                input_batch.seq_lens[:num_reqs],
                spec,
                self.cache_config.mamba_cache_mode,
            )
            pages = table[:, : out.shape[-1]] if out.ndim == 3 else table[:, 0]
            out[row, :num_reqs].copy_(pages, non_blocking=True)
        return out

    def prepare_attn(
        self,
        input_batch: InputBatch,
        cudagraph_mode: CUDAGraphMode,
        block_tables: tuple[torch.Tensor, ...],
        slot_mappings: torch.Tensor,
        attn_groups: list[list[AttentionGroup]],
        kv_cache_config: KVCacheConfig,
        for_capture: bool = False,
    ) -> dict[str, Any]:
        # Capture dummy inputs are built before attention metadata. Resolve PLE
        # host rows here, still before the captured model forward executes.
        if self.ple is not None:
            self._ensure_ple_group_ids(kv_cache_config)
        if self._align_mode and not _has_mamba_groups(kv_cache_config):
            self._align_mode = False
        return super().prepare_attn(
            input_batch,
            cudagraph_mode,
            block_tables,
            slot_mappings,
            attn_groups,
            kv_cache_config,
            for_capture,
        )

    def _log_kv_cache_layout_once(self, kv_cache_config: KVCacheConfig) -> None:
        """Dump the per-group block/page layout that decides APC hit length.

        The compressed-K group's page is a fraction of the main KV page, so
        ``unify_kv_cache_spec_page_size`` may scale its ``block_size`` up
        instead of padding its page. Cache hits are rounded down to the LCM of
        the group block sizes, so an LCM above ``max_model_len`` silently pins
        the hit rate at zero -- worth one line in the log rather than a bisect.
        """
        if self._logged_kv_cache_layout:
            return
        self._logged_kv_cache_layout = True
        block_sizes = []
        for group_id, group in enumerate(kv_cache_config.kv_cache_groups):
            spec = group.kv_cache_spec
            block_sizes.append(spec.block_size)
            logger.warning(
                "Qwen4Exp KV group %d: %s layers=%d block_size=%d page_bytes=%d",
                group_id,
                type(spec).__name__,
                len(group.layer_names),
                spec.block_size,
                spec.page_size_bytes,
            )
        logger.warning(
            "Qwen4Exp KV layout: num_blocks=%d cache_block_size=%d "
            "hit_alignment(LCM)=%d hash_block_size(GCD)=%d max_model_len=%d "
            "prefix_caching=%s mamba_cache_mode=%s zeroing=%s",
            kv_cache_config.num_blocks,
            self.cache_config.block_size,
            math.lcm(*block_sizes),
            math.gcd(*block_sizes),
            self.max_model_len,
            self.cache_config.enable_prefix_caching,
            self.cache_config.mamba_cache_mode,
            kv_cache_config.needs_kv_cache_zeroing,
        )
        compilation_config = self.vllm_config.compilation_config
        max_capture = compilation_config.max_cudagraph_capture_size
        decode_max_bs = self.max_num_reqs * (
            resolve_num_speculative_tokens(self.vllm_config) + 1
        )
        if max_capture is not None:
            decode_max_bs = min(decode_max_bs, max_capture)
        logger.warning(
            "Qwen4Exp CUDA graph: mode=%s capture_sizes=%s "
            "decode_cudagraph_max_bs=%d max_capture_size=%s",
            compilation_config.cudagraph_mode,
            compilation_config.cudagraph_capture_sizes,
            decode_max_bs,
            max_capture,
        )

    def _stage_state_indices(self, input_batch: InputBatch) -> torch.Tensor:
        num_reqs = input_batch.num_reqs
        padded_num_reqs = input_batch.num_reqs_after_padding
        out = self._state_indices_buf[:padded_num_reqs]
        out[:num_reqs].copy_(input_batch.idx_mapping[:num_reqs], non_blocking=True)
        out[num_reqs:].fill_(-1)
        return out

    def prepare_inputs(
        self, input_batch: InputBatch, req_states: RequestState
    ) -> dict[str, Any]:
        model_inputs = super().prepare_inputs(input_batch, req_states)
        num_reqs = input_batch.num_reqs
        padded_num_reqs = input_batch.num_reqs_after_padding
        state_indices = self._stage_state_indices(input_batch)
        if self.ple is None:
            model_inputs["state_indices"] = state_indices
            return model_inputs

        # Non-first PP ranks have model_inputs["input_ids"] blanked by the
        # runner after merging prepare_inputs(); stage into the persistent
        # buffer so both eager and FULL CUDA Graph replay read live tokens.
        raw_buf = getattr(self, "_raw_input_ids_buf", None)
        if raw_buf is not None:
            n_tokens = input_batch.input_ids.shape[0]
            padded_tokens = max(
                n_tokens,
                int(getattr(input_batch, "num_tokens_after_padding", n_tokens)),
            )
            if padded_tokens > raw_buf.shape[0]:
                raise RuntimeError(
                    f"Qwen4Exp raw_input_ids staging overflow: padded_tokens="
                    f"{padded_tokens} exceeds buffer capacity {raw_buf.shape[0]}"
                )
            raw_ids = raw_buf[:padded_tokens]
            raw_ids[:n_tokens].copy_(input_batch.input_ids, non_blocking=True)
            if padded_tokens > n_tokens:
                raw_ids[n_tokens:].zero_()
            model_inputs["raw_input_ids"] = raw_ids

        query_start_loc = self._query_start_loc_buf[: padded_num_reqs + 1]
        query_start_loc.copy_(
            input_batch.query_start_loc[: padded_num_reqs + 1], non_blocking=True
        )
        model_inputs["query_start_loc"] = query_start_loc
        if not self._ple_state_indices_ready:
            # Initial memory profiling skips attention preparation, so
            # preprocess_state() has no block tables from which to gather the
            # PLE page ids. Treat that batch as stateless just like cudagraph
            # capture: run the math with EOS left context and skip every
            # PLE/QSA state write.
            model_inputs["state_indices"] = None
            ngram_context = self._ngram_ctx_buf[:padded_num_reqs]
            ngram_context.fill_(self.ngram_eos_token_id)
            model_inputs["ngram_context"] = ngram_context
            model_inputs["ple_state_indices"] = None
            model_inputs["ple_conv_state"] = None
            model_inputs["ple_starts"] = None
            model_inputs["ple_has_initial_state"] = None
            return model_inputs
        self._ple_state_indices_ready = False
        # Both the n-gram lookup and the PLE initial-state/start inputs read
        # the accepted prefix. Gather it once per step, including after rollback.
        slots = state_indices[:num_reqs].long()
        starts = self._ple_start_buf[:padded_num_reqs]
        active_starts = starts[:num_reqs]
        active_starts.copy_(req_states.num_computed_tokens.gpu[slots])

        # Consumed by the PLE conv directly and forwarded to the QSA carry by
        # Qwen4ExpModel.forward, so both read the same step's slot map.
        model_inputs["state_indices"] = state_indices
        ngram_context = self._ngram_ctx_buf[:padded_num_reqs]
        self._build_ngram_context(
            slots, active_starts, req_states.all_token_ids.gpu, ngram_context[:num_reqs]
        )
        if num_reqs < padded_num_reqs:
            ngram_context[num_reqs:].fill_(self.ngram_eos_token_id)
        model_inputs["ngram_context"] = ngram_context
        model_inputs["ple_state_indices"] = self._ple_idx_buf[:, :padded_num_reqs]
        model_inputs["ple_conv_state"] = None
        if resolve_num_speculative_tokens(self.vllm_config):
            if num_reqs < padded_num_reqs:
                starts[num_reqs:].zero_()
            model_inputs["ple_starts"] = starts
            model_inputs["ple_has_initial_state"] = None
        else:
            has_initial_state = self._ple_has_initial_state_buf[:padded_num_reqs]
            has_initial_state[:num_reqs].copy_((active_starts > 0).to(torch.uint8))
            if num_reqs < padded_num_reqs:
                has_initial_state[num_reqs:].zero_()
            model_inputs["ple_starts"] = None
            model_inputs["ple_has_initial_state"] = has_initial_state
        return model_inputs

    def prepare_dummy_inputs(self, num_reqs: int, num_tokens: int) -> dict[str, Any]:
        model_inputs = super().prepare_dummy_inputs(num_reqs, num_tokens)
        # -1 keeps QSA carry reads/writes inert during capture while preserving
        # the non-None branch that replay needs.
        model_inputs["state_indices"] = self._state_indices_buf[:num_reqs].fill_(-1)
        if self.ple is None:
            return model_inputs
        raw_buf = getattr(self, "_raw_input_ids_buf", None)
        if raw_buf is not None:
            model_inputs["raw_input_ids"] = raw_buf[:num_tokens].zero_()
        base = num_tokens // num_reqs
        extra = num_tokens % num_reqs
        lens = [base + 1 if i >= num_reqs - extra else base for i in range(num_reqs)]
        starts = [0]
        for length in lens:
            starts.append(starts[-1] + length)
        query_start_loc = self._query_start_loc_buf[: num_reqs + 1]
        query_start_loc.copy_(
            torch.tensor(starts, dtype=torch.int32, device=self.device)
        )
        model_inputs["query_start_loc"] = query_start_loc
        model_inputs["ngram_context"] = self._ngram_ctx_buf[:num_reqs].fill_(
            self.ngram_eos_token_id
        )
        model_inputs["ple_state_indices"] = self._ple_idx_buf[:, :num_reqs].fill_(
            NULL_BLOCK_ID
        )
        model_inputs["ple_conv_state"] = None
        if resolve_num_speculative_tokens(self.vllm_config):
            model_inputs["ple_starts"] = self._ple_start_buf[:num_reqs].zero_()
            model_inputs["ple_has_initial_state"] = None
        else:
            model_inputs["ple_starts"] = None
            model_inputs["ple_has_initial_state"] = self._ple_has_initial_state_buf[
                :num_reqs
            ].zero_()
        return model_inputs

    def _build_ngram_context(
        self,
        slots: torch.Tensor,
        starts: torch.Tensor,
        all_token_ids: torch.Tensor,
        out: torch.Tensor,
    ) -> torch.Tensor:
        """Left context ``[num_reqs, ngram_size - 1]`` for the n-gram hash.

        The context is the tail of each request's already-computed tokens, so it
        is *derived* rather than carried: V2 keeps ``all_token_ids`` and
        ``num_computed_tokens`` current on GPU (sampled tokens are appended by
        ``post_update``), which means there is no rolling buffer to get out of
        sync across chunked-prefill steps or to restore on resume. Positions
        before the start of the sequence read as EOS, matching the HF reference's
        context-boundary handling.
        """
        if self.ngram_ctx_len == 0:
            return out
        cols = starts.unsqueeze(1) + self._ngram_col_offsets
        context = all_token_ids[slots.unsqueeze(1), cols.clamp_min(0)]
        out.copy_(
            torch.where(cols >= 0, context, self.ngram_eos_token_id).to(torch.int32)
        )
        return out


def collect_mamba_states(
    kv_cache_config: KVCacheConfig,
    mamba_group_ids: list[int],
    copy_funcs: tuple[Any, ...],
    forward_context: dict[str, Any],
) -> tuple[list[torch.Tensor], list[int], list[bool]]:
    """Flatten the mamba state tensors into (layer, state-type) order.

    The order must match ``MambaSpecDecodeGPUContext``'s metadata arrays --
    group-major, then layer, then state type -- because the block tables are
    handed over per group and indexed by the group slot recorded here. The
    conv/temporal split comes from the model's copy functions, as upstream.
    """
    is_conv_by_type = [func is get_conv_copy_spec for func in copy_funcs]
    states: list[torch.Tensor] = []
    groups: list[int] = []
    is_conv: list[bool] = []
    for group_slot, group_id in enumerate(mamba_group_ids):
        for layer_name in kv_cache_config.kv_cache_groups[group_id].layer_names:
            layer = forward_context[layer_name]
            kv_caches = layer.kv_cache
            assert len(kv_caches) == len(copy_funcs), (
                f"{layer_name}: {len(kv_caches)} state tensors for "
                f"{len(copy_funcs)} state types"
            )
            base_count = getattr(layer, "_base_state_count", 2)
            has_ple = getattr(layer, "ple_window_shape", None) is not None
            has_qsa = getattr(layer, "qsa_carry_shape", None) is not None
            ple_idx = base_count if has_ple else -1
            qsa_idx = (base_count + int(has_ple)) if has_qsa else -1
            for state_type_idx, state in enumerate(kv_caches):
                if state_type_idx == qsa_idx:
                    continue
                if state_type_idx == ple_idx and not getattr(
                    layer, "hosts_ple_window", False
                ):
                    continue
                states.append(state)
                groups.append(group_slot)
                is_conv.append(is_conv_by_type[state_type_idx])
    return states, groups, is_conv


def _has_mamba_groups(kv_cache_config: KVCacheConfig) -> bool:
    """Return True when kv_cache_config contains at least one Mamba group."""
    for group in kv_cache_config.kv_cache_groups:
        spec = group.kv_cache_spec
        if isinstance(spec, UniformTypeKVCacheSpecs):
            spec = spec.first_spec
        if isinstance(spec, MambaSpec) and group.layer_names:
            return True
    return False


def _find_ple_layers(model: nn.Module) -> tuple[nn.Module, ...]:
    """Locate all PLE layers in deterministic decoder-layer order."""

    return tuple(
        sorted(
            (
                module
                for module in model.modules()
                if type(module).__name__ == "Qwen4ExpPLELayer"
            ),
            key=lambda module: int(module.layer_idx),
        )
    )
