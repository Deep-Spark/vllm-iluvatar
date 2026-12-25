# SPDX-License-Identifier: Apache-2.0
"""Eager decoder-side bounded replay for the native V4.1 target."""

from copy import copy
from dataclasses import dataclass, replace

import numpy as np
import torch
import torch.distributed as dist
from vllm.config import CUDAGraphMode, set_current_vllm_config
from vllm.distributed import get_dp_group
from vllm.forward_context import BatchDescriptor, DPMetadata
from vllm.logger import init_logger
from vllm.models.deepseek_v41.nvidia.model_state import ReplayAttnMetadata
from vllm.v1.worker.gpu.attn_utils import build_slot_mappings_by_layer
from vllm.v1.worker.gpu.model_states.default import DefaultModelState
from vllm.v1.worker.utils import prepare_kernel_block_sizes

logger = init_logger(__name__)


def _dp8_env(name: str, default: str | None = None):
    from vllm_iluvatar.models.deepseek_v41.perf.ivcore30.dp8_options import dp8_getenv

    return dp8_getenv(name, default)


def _v41_env(name: str, default: str = "") -> str:
    from vllm_iluvatar import envs as ilu_envs
    from vllm_iluvatar.ilu_util import arch

    if not (arch.is_ivcore30() and bool(ilu_envs.VLLM_ILU_DSV41_PERF)):
        return default
    import os

    return os.environ.get(name, default)


def _skip_empty_for_budget(scheduler):
    if _dp8_env("DP8_REPLAY_SKIP_EMPTY_TAIL") != "1":
        return False
    limit = int(_dp8_env("DP8_REPLAY_SKIP_EMPTY_TAIL_MAX_BUDGET", "0"))
    if limit < 0:
        raise ValueError("DP8_REPLAY_SKIP_EMPTY_TAIL_MAX_BUDGET must be nonnegative")
    if limit and scheduler.max_num_batched_tokens > limit:
        logger.info(
            "DP8_REPLAY_SKIP_EMPTY_TAIL_BUDGET_BYPASS budget=%d limit=%d",
            scheduler.max_num_batched_tokens,
            limit,
        )
        return False
    return True


def tail_layout(
    starts: np.ndarray,
    seq_ends: np.ndarray,
    window: int,
    *,
    keep_all=False,
    tail_start=None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Map compact query rows to full rows; floors are absolute KV positions."""
    lengths = np.diff(starts)
    floors = np.where(lengths > window, seq_ends - window, 0)
    if tail_start is not None:
        floors = np.minimum(np.maximum(floors, tail_start), seq_ends - 1)
    floors = np.where(keep_all, 0, floors)
    kept = np.minimum(lengths, seq_ends - floors)
    compact = np.empty_like(starts)
    compact[0] = 0
    np.cumsum(kept, out=compact[1:])
    rows = np.arange(compact[-1], dtype=np.int64)
    rows += np.repeat(starts[1:] - compact[1:], kept)
    return compact, rows, floors


def has_real_tail(seq_ends, tail_start, keep_all):
    """Classify before the one-row floor is applied to nonterminal chunks."""
    return tail_start is None or bool(np.any(keep_all) or np.any(seq_ends > tail_start))


class ReplayPacketWorkspace:
    """Buffers for variable-size FP8 packets on a single eager execution stream."""

    def __init__(self, max_rows, device):
        self.capacity = max_rows
        self.send = torch.zeros((max_rows, 5184), dtype=torch.int8, device=device)
        self.recv = self.send.new_zeros((8 * max_rows, 5184))
        self.compact = torch.zeros_like(self.recv)
        self.indices = torch.zeros(8 * max_rows, dtype=torch.int64, device=device)
        self.layout = None

    def packet_for(self, sizes, rank):
        layout = (sizes, rank)
        if self.layout != layout:
            tile, total = max(sizes), sum(sizes)
            self.local = self.send[: sizes[rank]]
            self.padded = self.send[:tile]
            self.padded[sizes[rank] :].zero_()
            self.received = self.recv[: 8 * tile]
            self.output = self.compact[:total]
            self.index = self.indices[:total]
            offset = 0
            for i, rows in enumerate(sizes):
                torch.arange(
                    i * tile, i * tile + rows, out=self.index[offset : offset + rows]
                )
                offset += rows
            self.layout = layout
        return self.local

    def gather(self, communicator):
        communicator.all_gather_into_tensor(self.received, self.padded)
        return torch.index_select(self.received, 0, self.index, out=self.output)


@dataclass
class ReplayBatch:
    rows: torch.Tensor
    metadata: dict
    slots: dict
    has_real_tail: bool = True
    row_slice: slice | None = None
    small_is_padding: torch.Tensor | None = None

    def select(self, tensor: torch.Tensor | None, dim: int = 0) -> torch.Tensor | None:
        if tensor is None:
            return None
        if self.row_slice is not None:
            if dim == 0:
                return tensor[self.row_slice]
            if dim == 1:
                return tensor[:, self.row_slice]
        return tensor.index_select(dim, self.rows)

    def restore(
        self, tensor: torch.Tensor, size: int, *, reuse_arena: bool = False
    ) -> torch.Tensor:
        if reuse_arena and tensor.is_cuda and tensor.dim() == 2:
            from vllm_iluvatar.models.deepseek_v41.perf.ivcore30.dp8_moe_backend import (
                _CompactArena,
            )

            buf = _CompactArena._cache.get((tensor.device, "p1_comb"))
            need = size * tensor.shape[1] * tensor.element_size()
            if buf is not None and buf.numel() >= need:
                out, _ = _CompactArena.view_at(
                    buf, 0, (size, tensor.shape[1]), tensor.dtype
                )
                if self.row_slice is not None:
                    out[self.row_slice].copy_(tensor)
                else:
                    out.index_copy_(0, self.rows, tensor)
                return out
        out = tensor.new_zeros((size, *tensor.shape[1:]))
        if self.row_slice is not None:
            out[self.row_slice].copy_(tensor)
            return out
        return out.index_copy_(0, self.rows, tensor)


class _TailReplayMetadata(ReplayAttnMetadata):
    """Use the original KV floor only at the source that wrote the full chunk."""

    def __init__(self, tail_floor, source_floor, source_prefix):
        super().__init__(tail_floor)
        self.source_floor = source_floor
        self.source_prefix = source_prefix

    def get_extra_attn_kwargs(self, builder, num_reqs):
        kwargs = super().get_extra_attn_kwargs(builder, num_reqs)
        if kwargs and self.source_prefix in builder.layer_names:
            kwargs["replay_start"] = self.source_floor[:num_reqs]
        return kwargs


def _tail_horizon(cfg, window):
    """Match upstream's prompt-tail clipping when later eager steps can rebuild it."""
    if (
        cfg.model_config.supports_multimodal_inputs
        or cfg.scheduler_config.policy == "priority"
    ):
        return None
    graph = cfg.compilation_config
    graph_rows = (
        (graph.max_cudagraph_capture_size or 0)
        if graph.cudagraph_mode != CUDAGraphMode.NONE
        else 0
    )
    scheduler = cfg.scheduler_config
    spec = cfg.speculative_config
    draft_slots = spec.max_num_new_slots_for_drafting if spec else 0
    dropped = (
        spec.num_speculative_tokens if spec and spec.enable_adaptive_verification else 0
    )
    budget = min(
        scheduler.max_num_scheduled_tokens or scheduler.max_num_batched_tokens,
        scheduler.max_num_batched_tokens - scheduler.max_num_seqs * draft_slots,
    )
    budget -= scheduler.max_num_seqs * dropped
    if scheduler.long_prefill_token_threshold > 0:
        budget = min(budget, scheduler.long_prefill_token_threshold)
    return graph_rows + 2 * window if budget > graph_rows + window else None


class PrefillReplay:
    """Prepare tail rows for eager target attention on the current PP stage."""

    @classmethod
    def for_model(cls, cfg, model):
        config = model.config
        parallel = cfg.parallel_config
        cut = max(config.kv_source_layer_ids)
        # The source and its entire suffix must use the same replay batch.
        if not (
            model.start_layer <= cut < model.end_layer - 1
            and model.end_layer == config.num_hidden_layers
        ):
            return None
        spec = cfg.speculative_config
        draft = spec.draft_model_config.hf_config if spec else None
        transfer = cfg.kv_transfer_config
        # Full-depth PD producers still run layers after the last KV source.
        # The local Offload benchmark can opt those layers into decoder replay.
        producer_replay = (
            _v41_env("VLLM_ILU_V41_DECODER_REPLAY") == "1"
            and transfer is not None
            and transfer.kv_role == "kv_producer"
        )
        if (
            (transfer is not None and not producer_replay)
            or cfg.lora_config is not None
            or cfg.aux_output_config.enable_return_routed_experts
            or parallel.prefill_context_parallel_size != 1
            or parallel.decode_context_parallel_size != 1
            or parallel.use_sequence_parallel_moe
            or parallel.use_ubatching
            or any(
                model.layers[i].ffn.experts.moe_config.is_sequence_parallel
                for i in range(cut, model.end_layer)
            )
            or any(i >= cut for i in config.engram_layer_ids)
            or cut not in config.index_source_layer_ids
            or (
                config.candidate_topk_blocks and config.candidate_source_layer_id != cut
            )
            or (
                spec
                and (
                    not spec.use_dspark()
                    or getattr(draft, "sliding_window", None) is None
                    or draft.sliding_window > config.sliding_window
                    or any(
                        t != "sliding_attention"
                        for t in getattr(draft, "layer_types", ()) or ()
                    )
                )
            )
        ):
            return None
        attn = model.layers[cut].attn
        if not attn.swa_cache_layer.bounded_replay or attn.compress_ratio > 1:
            return None
        prefixes = set()
        for i in range(cut, model.end_layer):
            attn = model.layers[i].attn
            prefixes.add(attn.swa_cache_layer.prefix)
            if attn.compressed_cache_prefix:
                prefixes.add(attn.compressed_cache_prefix)
            if attn.indexer is not None:
                prefixes.add(attn.indexer.k_cache.prefix)
        source = model.layers[cut]
        keep = config.sliding_window
        horizon = _tail_horizon(cfg, config.sliding_window)
        raw_keep = _v41_env("VLLM_ILU_V41_DECODER_REPLAY_KEEP", "").strip()
        if producer_replay and raw_keep:
            keep = int(raw_keep)
            if keep < config.sliding_window:
                return None
            # Keep only the prompt tail that decoder replay rebuilds.
            horizon = keep
        return cls(
            cut,
            config.sliding_window,
            model.layers[cut].attn.swa_cache_layer.prefix,
            prefixes,
            tail_horizon=horizon,
            keep=keep,
            skip_empty_tail=(
                producer_replay
                and spec is None
                and keep == horizon
                and parallel.data_parallel_size == 8
                and parallel.pipeline_parallel_size
                == parallel.tensor_parallel_size
                == 1
                and _skip_empty_for_budget(cfg.scheduler_config)
                and source.engram is None
                and not source.attn.is_kv_sender
                and source.attn.compress_ratio == 1
                and source.attn.is_kv_source
                and source.attn.compressor is not None
                and source.attn.compressor.state_cache is None
                and source.attn.indexer is not None
                and source.attn.indexer.owns_k
                and source.attn.kv_cache_dtype == "fp8_e4m3"
                and source.attn.compressed_kv_format is None
            ),
        )

    def __init__(
        self,
        cut,
        window,
        first,
        prefixes,
        *,
        tail_horizon=None,
        keep=None,
        skip_empty_tail=False,
    ):
        self.cut = cut
        self.tail_horizon = tail_horizon
        self.window = window
        self.keep = window if keep is None else keep
        self.first = first
        self.prefixes = prefixes
        self.groups = None
        self.full_requests = set()
        self.skip_empty_tail = skip_empty_tail
        self.skipped_steps = 0
        self._h2d_ring = None
        self._h2d_ring_idx = 0

    def _get_h2d_slot(self, device, n_idx: int, n_meta: int):
        use_pin = device.type == "cuda"
        if self._h2d_ring is None:
            idx_cap = max(4096, 1 << max(0, n_idx - 1).bit_length())
            meta_cap = max(256, 1 << max(0, n_meta - 1).bit_length())
            self._h2d_ring = [
                [
                    torch.empty(idx_cap, dtype=torch.int64, pin_memory=use_pin),
                    torch.empty(idx_cap, dtype=torch.int64, device=device),
                    torch.empty(meta_cap, dtype=torch.int32, pin_memory=use_pin),
                    torch.empty(meta_cap, dtype=torch.int32, device=device),
                    torch.cuda.Event() if use_pin else None,
                ]
                for _ in range(4)
            ]
        slot = self._h2d_ring[self._h2d_ring_idx]
        self._h2d_ring_idx = (self._h2d_ring_idx + 1) % len(self._h2d_ring)
        ev = slot[4]
        if ev is not None and not ev.query():
            ev.synchronize()
        if n_idx > slot[0].numel():
            cap = 1 << (n_idx - 1).bit_length()
            slot[0] = torch.empty(cap, dtype=torch.int64, pin_memory=use_pin)
            slot[1] = torch.empty(cap, dtype=torch.int64, device=device)
        if n_meta > slot[2].numel():
            cap = 1 << (n_meta - 1).bit_length()
            slot[2] = torch.empty(cap, dtype=torch.int32, pin_memory=use_pin)
            slot[3] = torch.empty(cap, dtype=torch.int32, device=device)
        return slot

    def _copy_groups(self, state, groups, kv_config):
        sizes = prepare_kernel_block_sizes(kv_config, groups)
        result = []
        for i, members in enumerate(groups):
            copies = []
            for group in members:
                # The source layer has every row's SWA KV. The later layers
                # have a different floor and cannot share its metadata builder.
                for keys in ({self.first}, self.prefixes - {self.first}):
                    names = [name for name in group.layer_names if name in keys]
                    if names:
                        cloned = replace(group, layer_names=names, metadata_builders=[])
                        cloned.create_metadata_builders(
                            state.vllm_config,
                            state.device,
                            sizes[i] if i < len(sizes) else None,
                        )
                        copies.append(cloned)
            result.append(copies)
        return result

    def plan(self, batch):
        n = batch.num_reqs
        if (
            not n
            or not batch.is_prefilling_np[:n].any()
            or batch.fast_prefill is not None
        ):
            return None
        starts = batch.query_start_loc_np[: n + 1]
        ends = batch.seq_lens_cpu_upper_bound[:n].numpy()
        keep_all = ~batch.is_prefilling_np[:n]
        if batch.num_draft_tokens_per_req is not None:
            keep_all |= batch.num_draft_tokens_per_req[:n] > 0
        if self.full_requests:
            keep_all = keep_all | np.asarray(
                [key in self.full_requests for key in batch.req_ids[:n]]
            )
        tail_start = (
            None
            if self.tail_horizon is None
            else batch.prefill_len_np[:n] - self.tail_horizon
        )
        compact, indices, floors = tail_layout(
            starts, ends, self.keep, keep_all=keep_all, tail_start=tail_start
        )
        computed = batch.num_computed_prefill_tokens_np[:n]
        if len(indices) == starts[-1] and not np.any(
            floors > np.maximum(computed - self.window + 1, 0)
        ):
            return None
        return (n, starts, ends, keep_all, tail_start, compact, indices, floors)

    def prepare(self, state, batch, tables, slots, groups, kv_config, *, _plan=None):
        plan = self.plan(batch) if _plan is None else _plan
        if plan is None:
            return None
        n, starts, ends, keep_all, tail_start, compact, indices, floors = plan
        n_idx = len(indices)
        row_slice = (
            slice(int(indices[0]), int(indices[-1]) + 1)
            if (
                n_idx > 0
                and int(indices[-1]) - int(indices[0]) == n_idx - 1
                and (n_idx == 1 or bool(np.all(np.diff(indices) == 1)))
            )
            else None
        )
        replay_info = getattr(state, "_replay", None)
        replay_start_np_table = getattr(state, "_replay_start_np", None)
        if (
            replay_start_np_table is not None
            and replay_info is not None
            and replay_info[0] > 0
        ):
            original_np = np.where(
                batch.is_prefilling_np[:n],
                replay_start_np_table[batch.idx_mapping_np[:n]],
                0,
            ).astype(np.int32)
        else:
            original_np = np.zeros(n, dtype=np.int32)
        late_np = np.maximum(original_np, floors).astype(np.int32)

        has_draft = bool(batch.num_draft_tokens)
        n_meta = (n + 1) + n + ((n + 1) if has_draft else 0)
        pin_idx, gpu_idx, pin_meta, gpu_meta, h2d_ev = self._get_h2d_slot(
            state.device, n_idx, n_meta
        )
        pin_idx[:n_idx].numpy()[:] = indices
        meta_np = pin_meta[:n_meta].numpy()
        meta_np[: n + 1] = compact
        meta_np[n + 1 : 2 * n + 1] = late_np
        if has_draft:
            meta_np[2 * n + 1 : n_meta] = starts - compact
        rows = gpu_idx[:n_idx]
        rows.copy_(pin_idx[:n_idx], non_blocking=True)
        meta_gpu = gpu_meta[:n_meta]
        meta_gpu.copy_(pin_meta[:n_meta], non_blocking=True)
        if h2d_ev is not None:
            h2d_ev.record()
        counts = np.diff(compact)
        if has_draft:
            # Verification requests lead the batch and keep every row. Adaptive
            # verification can move their internal boundaries on device while
            # preserving the total size of that prefix.
            dropped_before = meta_gpu[2 * n + 1 : n_meta]
            query_start_loc = batch.query_start_loc[: n + 1] - dropped_before
        else:
            query_start_loc = meta_gpu[: n + 1]
        small_positions = (
            batch.positions[row_slice]
            if row_slice is not None
            else batch.positions.index_select(0, rows)
        )
        small_is_padding = (
            batch.is_padding[row_slice]
            if row_slice is not None
            else batch.is_padding.index_select(0, rows)
        )
        small = replace(
            batch,
            num_tokens=len(indices),
            num_tokens_after_padding=len(indices),
            num_reqs_after_padding=n,
            num_scheduled_tokens=counts,
            max_query_len=max(int(counts.max()), batch.max_query_len or 0),
            positions=small_positions,
            is_padding=small_is_padding,
            query_start_loc_np=compact,
            query_start_loc=query_start_loc,
        )
        small_slots = (
            slots[:, row_slice]
            if row_slice is not None
            else slots.index_select(1, rows)
        )
        if self.groups is None:
            with set_current_vllm_config(state.vllm_config):
                self.groups = self._copy_groups(state, groups, kv_config)
        original = state._replay_start[:n]
        late = meta_gpu[n + 1 : 2 * n + 1]
        if late.dtype != original.dtype:
            late = late.to(dtype=original.dtype)
        replay_metadata = _TailReplayMetadata(late, original, self.first)

        from vllm_iluvatar.models.deepseek_v41.perf.ivcore30.runtime.attn_step_cache import (
            replay_start_cpu_scope,
        )

        replay_cpu_map = {
            original.data_ptr(): torch.from_numpy(original_np),
            late.data_ptr(): torch.from_numpy(late_np),
        }
        with replay_start_cpu_scope(replay_cpu_map):
            md = DefaultModelState.prepare_attn(
                state,
                small,
                CUDAGraphMode.NONE,
                tables,
                small_slots,
                self.groups,
                kv_config,
                model_specific_attn_metadata=replay_metadata,
            )
        return ReplayBatch(
            rows,
            md,
            build_slot_mappings_by_layer(small_slots, kv_config),
            has_real_tail=not self.skip_empty_tail
            or has_real_tail(ends, tail_start, keep_all),
            row_slice=row_slice,
            small_is_padding=small_is_padding,
        )

    def context(self, outer, parallel, full_size, *, can_skip_empty_tail=False):
        """Agree at the forward boundary, including DP ranks executing dummy steps."""
        if outer.cudagraph_runtime_mode != CUDAGraphMode.NONE:
            return None, None
        md = outer.attn_metadata
        batch = (
            getattr(md.get(self.first), "prefill_replay", None)
            if isinstance(md, dict)
            else None
        )
        dp = outer.dp_metadata
        if dp is not None and parallel.data_parallel_size > 1:
            if getattr(dp, "all_ranks_decode_only", False):
                return None, None
            if (
                self.tail_horizon is None
                and int(dp.num_tokens_across_dp_cpu.max()) <= self.window
            ):
                return None, None
            from vllm.v1.worker.dp_utils import should_skip_dp_coordination

            if should_skip_dp_coordination():
                return None, None
            # A shorter query can need a different KV floor without losing any rows.
            dp_size = dp.num_tokens_across_dp_cpu.numel()
            counts = torch.zeros(
                dp_size + 1 + int(self.skip_empty_tail),
                dtype=dp.num_tokens_across_dp_cpu.dtype,
            )
            counts[dp_size] = int(batch is not None)
            if self.skip_empty_tail:
                from vllm_iluvatar.v1.worker.idle_dummy_state import is_idle_dummy_batch

                # Missing metadata also occurs for untrimmed live requests.
                # Only the worker's explicit idle scope may cast an empty vote.
                needs_suffix = (
                    batch.has_real_tail
                    if batch is not None
                    else not is_idle_dummy_batch()
                )
                # Wider compact batches use the fast mHC path. Preserve their
                # original dispatch until that producer is covered too.
                wide = batch is not None and len(batch.rows) > 16
                counts[-1] = int(not can_skip_empty_tail or needs_suffix or wide)
            counts[parallel.data_parallel_rank] = (
                len(batch.rows) if batch else full_size
            )
            dist.all_reduce(counts, group=get_dp_group().cpu_group)
            if not counts[dp_size].item():
                return None, None
            scoped = copy(outer)
            scoped.dp_metadata = DPMetadata.make(
                parallel, len(batch.rows) if batch else full_size, counts[:dp_size]
            )
            if self.skip_empty_tail and counts[-1].item() == 0:
                scoped._replay_skip_tail = True
            scoped.dp_metadata.all_ranks_decode_only = False
        elif batch is None:
            return None, None
        else:
            scoped = copy(outer)
        if hasattr(scoped, "_ilu_gathered_router_padding"):
            del scoped._ilu_gathered_router_padding
        if batch is not None:
            scoped.attn_metadata = batch.metadata
            scoped.slot_mapping = batch.slots
            scoped.batch_descriptor = BatchDescriptor(num_tokens=len(batch.rows))
            if outer.is_padding is not None:
                scoped.is_padding = (
                    batch.small_is_padding
                    if batch.small_is_padding is not None
                    else batch.select(outer.is_padding)
                )
        return batch, scoped
