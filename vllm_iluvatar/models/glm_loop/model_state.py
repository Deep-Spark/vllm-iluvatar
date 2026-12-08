# SPDX-License-Identifier: Apache-2.0
"""GLM-5.4 M-RoPE preparation for partitioned prefill batches."""

import torch
from vllm.v1.worker.gpu.model_states.default import DefaultModelState


class GlmLoopModelState(DefaultModelState):
    def __init__(self, vllm_config, model, encoder_cache, device):
        super().__init__(vllm_config, model, encoder_cache, device)
        self.use_pcp = vllm_config.parallel_config.prefill_context_parallel_size > 1

    def prepare_inputs(self, input_batch, req_states):
        if not self.use_pcp or self.rope_state is None:
            return super().prepare_inputs(input_batch, req_states)

        rope = self.rope_state
        output = rope.get_positions(input_batch.num_tokens_after_padding)
        if input_batch.num_reqs == 0:
            output.zero_()
            return {"positions": output}

        # A request can own two disjoint segments on the same rank. The
        # global token positions already staged by PCP identify both segments.
        rows = torch.arange(output.shape[1], device=output.device)
        ends = input_batch.query_start_loc[1 : input_batch.num_reqs + 1]
        segments = torch.searchsorted(ends, rows, right=True)
        request = input_batch.idx_mapping[segments.clamp_max(input_batch.num_reqs - 1)]
        position = input_batch.positions[: output.shape[1]]
        axes = torch.arange(rope.num_dims, device=output.device)[:, None]
        prefill = position < req_states.prefill_len.gpu[request]
        staged = rope.prefill_positions.gpu[
            request * rope.num_dims + axes, position.clamp(0, rope.max_model_len - 1)
        ]
        decode = position + rope.prefill_delta.gpu[request]
        output.copy_(
            torch.where(prefill, staged, decode).masked_fill(
                segments >= input_batch.num_reqs, 0
            )
        )
        return {"positions": output}
