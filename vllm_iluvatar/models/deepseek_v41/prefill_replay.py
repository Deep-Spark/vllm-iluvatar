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
from vllm.models.deepseek_v41.nvidia.model_state import ReplayAttnMetadata
from vllm.v1.worker.gpu.attn_utils import build_slot_mappings_by_layer
from vllm.v1.worker.gpu.model_states.default import DefaultModelState
from vllm.v1.worker.utils import prepare_kernel_block_sizes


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


@dataclass
class ReplayBatch:
    rows: torch.Tensor
    metadata: dict
    slots: dict

    def restore(self, tensor: torch.Tensor, size: int) -> torch.Tensor:
        return tensor.new_zeros((size, *tensor.shape[1:])).index_copy_(
            0, self.rows, tensor
        )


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
        if (
            cfg.kv_transfer_config is not None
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
        return cls(
            cut,
            config.sliding_window,
            model.layers[cut].attn.swa_cache_layer.prefix,
            prefixes,
            tail_horizon=_tail_horizon(cfg, config.sliding_window),
        )

    def __init__(self, cut, window, first, prefixes, *, tail_horizon=None):
        self.cut = cut
        self.tail_horizon = tail_horizon
        self.window = window
        self.first = first
        self.prefixes = prefixes
        self.groups = None
        self.full_requests = set()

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

    def prepare(self, state, batch, tables, slots, groups, kv_config):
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
            starts, ends, self.window, keep_all=keep_all, tail_start=tail_start
        )
        computed = batch.num_computed_prefill_tokens_np[:n]
        if len(indices) == starts[-1] and not np.any(
            floors > np.maximum(computed - self.window + 1, 0)
        ):
            return None
        rows = torch.from_numpy(indices).to(state.device)
        counts = np.diff(compact)
        if batch.num_draft_tokens:
            # Verification requests lead the batch and keep every row. Adaptive
            # verification can move their internal boundaries on device while
            # preserving the total size of that prefix.
            dropped_before = torch.from_numpy(starts - compact).to(state.device)
            query_start_loc = batch.query_start_loc[: n + 1] - dropped_before
        else:
            query_start_loc = torch.from_numpy(compact).to(state.device)
        small = replace(
            batch,
            num_tokens=len(indices),
            num_tokens_after_padding=len(indices),
            num_reqs_after_padding=n,
            num_scheduled_tokens=counts,
            max_query_len=max(int(counts.max()), batch.max_query_len or 0),
            positions=batch.positions.index_select(0, rows),
            is_padding=batch.is_padding.index_select(0, rows),
            query_start_loc_np=compact,
            query_start_loc=query_start_loc,
        )
        small_slots = slots.index_select(1, rows)
        if self.groups is None:
            with set_current_vllm_config(state.vllm_config):
                self.groups = self._copy_groups(state, groups, kv_config)
        original = state._replay_start[:n]
        late = torch.maximum(original, torch.from_numpy(floors).to(original))
        replay_metadata = _TailReplayMetadata(late, original, self.first)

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
            rows, md, build_slot_mappings_by_layer(small_slots, kv_config)
        )

    def context(self, outer, parallel, full_size):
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
            counts = torch.zeros(
                dp.num_tokens_across_dp_cpu.numel() + 1,
                dtype=dp.num_tokens_across_dp_cpu.dtype,
            )
            counts[-1] = int(batch is not None)
            counts[parallel.data_parallel_rank] = (
                len(batch.rows) if batch else full_size
            )
            dist.all_reduce(counts, group=get_dp_group().cpu_group)
            if not counts[-1].item():
                return None, None
            scoped = copy(outer)
            scoped.dp_metadata = DPMetadata.make(
                parallel, len(batch.rows) if batch else full_size, counts[:-1]
            )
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
                scoped.is_padding = outer.is_padding.index_select(0, batch.rows)
        return batch, scoped
