# SPDX-License-Identifier: Apache-2.0
"""Keep GLM autoregressive draft writes in the owning DCP cache shard."""

from functools import wraps


def release_dcp_graphs():
    """Destroy graph executables before the worker's NCCL communicators."""
    import torch
    from vllm.compilation.cuda_graph import CUDAGraphWrapper

    torch.cuda.synchronize()
    for wrapper in list(CUDAGraphWrapper._all_instances):
        for entry in wrapper.concrete_cudagraph_entries.values():
            if entry.cudagraph is not None:
                entry.cudagraph.reset()
        wrapper.clear_graphs()


def make_update_positions(orig):
    @wraps(orig)
    def update(
        self, positions, common_attn_metadata, batch_size, input_batch_size, block_size
    ):
        result = orig(
            self,
            positions,
            common_attn_metadata,
            batch_size,
            input_batch_size,
            block_size,
        )
        pc = self.vllm_config.parallel_config
        if (
            pc.decode_context_parallel_size > 1
            and any(arch in ("IluGlmMoeDsaMTPModel", "IluGlmMoeDsaFp8MTPModel")
                    for arch in (self.draft_model_config.hf_config.architectures or []))
        ):
            from vllm.distributed import get_dcp_group

            from vllm_iluvatar.model_executor.layers.dcp_sparse_utils import (
                remap_draft_slots,
            )

            # The base helper preserves clamping/padding and updates positions
            # and sequence lengths, but its block lookup assumes replicated KV.
            # It bounds that lookup, and no cache is written until after return.
            remap_draft_slots(
                result[:batch_size],
                common_attn_metadata.block_table_tensor,
                common_attn_metadata.slot_mapping,
                block_size,
                get_dcp_group(),
                pc.cp_kv_cache_interleave_size,
            )
        return result

    return update
