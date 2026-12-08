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
    starts: np.ndarray, seq_ends: np.ndarray, window: int
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Map compact query rows to full rows; floors are absolute KV positions."""
    lengths = np.diff(starts)
    kept = np.minimum(lengths, window)
    compact = np.empty_like(starts)
    compact[0] = 0
    np.cumsum(kept, out=compact[1:])
    rows = np.arange(compact[-1], dtype=np.int64)
    rows += np.repeat(starts[1:] - compact[1:], kept)
    floors = np.where(lengths > kept, seq_ends - kept, 0)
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


class PrefillReplay:
    """Prepare tail rows for eager target attention on the current PP stage."""

    @classmethod
    def for_model(cls, cfg, model):
        config = model.config
        parallel = cfg.parallel_config
        cut = max(config.kv_source_layer_ids)
        local_cut = max(cut, model.start_layer)
        if local_cut >= model.end_layer:
            return None
        spec = cfg.speculative_config
        draft = spec.draft_model_config.hf_config if spec else None
        if (
            cfg.kv_transfer_config is not None
            or cfg.lora_config is not None
            or cfg.aux_output_config.enable_return_routed_experts
            or parallel.prefill_context_parallel_size != 1
            or parallel.decode_context_parallel_size != 1
            or parallel.use_ubatching
            or any(
                model.layers[i].ffn.experts.moe_config.is_sequence_parallel
                for i in range(local_cut, model.end_layer)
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
        attn = model.layers[local_cut].attn
        if not attn.swa_cache_layer.bounded_replay or attn.compress_ratio > 1:
            return None
        prefixes = set()
        for i in range(local_cut, model.end_layer):
            attn = model.layers[i].attn
            prefixes.add(attn.swa_cache_layer.prefix)
            if attn.compressed_cache_prefix:
                prefixes.add(attn.compressed_cache_prefix)
            if attn.indexer is not None:
                prefixes.add(attn.indexer.k_cache.prefix)
        return cls(
            local_cut,
            config.sliding_window,
            model.layers[local_cut].attn.swa_cache_layer.prefix,
            prefixes,
            writes_source=local_cut == cut,
        )

    def __init__(self, cut, window, first, prefixes, *, writes_source=True):
        self.cut = cut
        self.writes_source = writes_source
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
            or batch.num_draft_tokens
            or batch.fast_prefill is not None
            or not self.full_requests.isdisjoint(batch.req_ids)
        ):
            return None
        starts = batch.query_start_loc_np[: n + 1]
        lengths = np.diff(starts)
        if lengths.max() <= self.window:
            return None
        ends = batch.num_computed_prefill_tokens_np[:n] + lengths
        compact, indices, floors = tail_layout(starts, ends, self.window)
        rows = torch.from_numpy(indices).to(state.device)
        counts = np.diff(compact)
        small = replace(
            batch,
            num_tokens=len(indices),
            num_tokens_after_padding=len(indices),
            num_reqs_after_padding=n,
            num_scheduled_tokens=counts,
            max_query_len=int(counts.max()),
            positions=batch.positions.index_select(0, rows),
            query_start_loc_np=compact,
            query_start_loc=torch.from_numpy(compact).to(state.device),
        )
        small_slots = slots.index_select(1, rows)
        if self.groups is None:
            with set_current_vllm_config(state.vllm_config):
                self.groups = self._copy_groups(state, groups, kv_config)
        original = state._replay_start[:n]
        late = torch.maximum(original, torch.from_numpy(floors).to(original))
        replay_metadata = (
            _TailReplayMetadata(late, original, self.first)
            if self.writes_source
            else ReplayAttnMetadata(late)
        )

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
            if int(dp.num_tokens_across_dp_cpu.max()) <= self.window:
                return None, None
            from vllm.v1.worker.dp_utils import should_skip_dp_coordination

            if should_skip_dp_coordination():
                return None, None
            counts = torch.zeros_like(dp.num_tokens_across_dp_cpu)
            counts[parallel.data_parallel_rank] = (
                len(batch.rows) if batch else full_size
            )
            dist.all_reduce(counts, group=get_dp_group().cpu_group)
            if torch.equal(counts, dp.num_tokens_across_dp_cpu):
                return None, None
            scoped = copy(outer)
            scoped.dp_metadata = DPMetadata.make(
                parallel, len(batch.rows) if batch else full_size, counts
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
