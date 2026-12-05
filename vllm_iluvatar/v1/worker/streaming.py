# SPDX-License-Identifier: Apache-2.0
"""Apply per-turn prompt scores and sampling state on the legacy GLM runner."""

from functools import wraps

import torch
from vllm.sampling_params import SamplingType


def install_prompt_score_update(runner):
    if getattr(runner, "_ilu_stream_prompt_scores", False):
        return
    original = runner._update_streaming_request

    @wraps(original)
    def update(req_id, data):
        previous = getattr(runner.requests[req_id], "sampling_params", None)
        state = original(req_id, data)
        state.in_progress_prompt_logprobs_cpu = None
        params = state.sampling_params
        if params is None or params.sampling_type != SamplingType.RANDOM_SEED:
            state.generator = None
        elif (
            state.generator is None or previous is None or previous.seed != params.seed
        ):
            # Match fresh admission on a seed change; an unchanged seed
            # continues from the generator's current position.
            state.generator = torch.Generator(device=runner.device).manual_seed(
                params.seed
            )
        width = params.prompt_logprobs if params is not None else None
        if width is None:
            runner.num_prompt_logprobs.pop(req_id, None)
        else:
            runner.num_prompt_logprobs[req_id] = (
                runner.input_batch.vocab_size if width == -1 else width
            )
        return state

    # [ILU override] V1 GPUModelRunner._update_streaming_request — apply turn-local scores and RNG.
    runner._update_streaming_request = update
    runner._ilu_stream_prompt_scores = True
