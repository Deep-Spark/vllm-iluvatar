# SPDX-License-Identifier: Apache-2.0
"""Connect the legacy GLM MTP worker's actual draft pass to cache publication.

The V1 worker and padded proposer hooks follow SWAPP/vllm at 341bf7d4.
Remove them when upstream supplies the scheduled successor and reports the
draft KV written by each batch to the scheduler.
"""

from copy import copy
from functools import wraps

import numpy as np
from vllm.v1.outputs import ModelRunnerOutput


def install_draft_kv_hooks(runner):
    # Only the final pipeline stage owns the MTP proposer.
    drafter = getattr(runner, "drafter", None)
    if drafter is None or getattr(runner, "_ilu_glm_draft_hooks", False):
        return

    padded = drafter.prepare_next_token_ids_padded
    propose = drafter.propose
    sample = runner.sample_tokens
    fits = None
    wrote_draft_kv = False
    missing = set()

    def safe_to_draft(metadata):
        # An asynchronously dispatched target batch may already be here when
        # the scheduler first learns about the skip. Use the native target-only
        # path (including its DP dummy forward) until readmission.
        return fits(metadata) and missing.isdisjoint(runner.input_batch.req_ids)

    @wraps(padded)
    def prepare_padded(
        sampled_token_ids, requests, gpu_input_batch, discard_request_mask
    ):
        count = gpu_input_batch.num_reqs
        discarded = runner.discard_request_mask.np[:count]
        if discarded.any():
            # V1 already computed these exclusive ends when building the discard
            # mask. Native padded backup reads get_token_id(count - 1). Give
            # discarded rows the next prompt position, as in the unpadded path.
            # The live input batch is also used by bookkeeping and async decode.
            view = copy(gpu_input_batch)
            ends = runner.optimistic_seq_lens_cpu[:count].numpy()
            view.num_tokens_no_spec = np.where(
                discarded, ends + 1, gpu_input_batch.num_tokens_no_spec[:count]
            )
            gpu_input_batch = view
        return padded(
            sampled_token_ids, requests, gpu_input_batch, discard_request_mask
        )

    @wraps(propose)
    def record_draft(*args, **kwargs):
        nonlocal wrote_draft_kv
        result = propose(*args, **kwargs)
        # The GLM proposer runs its first forward even when dynamic K is zero.
        # The DP dummy forward on a skipped batch never calls propose.
        wrote_draft_kv = True
        return result

    @wraps(sample)
    def sample_tokens(*args, **kwargs):
        nonlocal fits, wrote_draft_kv
        if missing and runner.execute_model_state is not None:
            step = runner.execute_model_state[0]
            missing.intersection_update(runner.requests)
            missing.difference_update(step.scheduled_cached_reqs.resumed_req_ids)
            missing.difference_update(req.req_id for req in step.scheduled_new_reqs)
            if not missing:
                runner._input_fits_in_drafter = fits
                fits = None
        wrote_draft_kv = False
        result = sample(*args, **kwargs)
        # AsyncGPUModelRunnerOutput.get_output returns this same dataclass.
        # The executor pickles its attributes together with the sampled tokens.
        packet = getattr(result, "_model_runner_output", result)
        if isinstance(packet, ModelRunnerOutput) and packet.req_ids:
            packet._ilu_draft_kv_written = wrote_draft_kv
            if not wrote_draft_kv:
                if fits is None:
                    # Install only after the first actual skip. Healthy workers
                    # keep the native fit check on their per-token path.
                    fits = runner._input_fits_in_drafter
                    # [ILU override] GPUModelRunner._input_fits_in_drafter — fence in-flight readers.
                    runner._input_fits_in_drafter = wraps(fits)(safe_to_draft)
                missing.update(packet.req_ids)
        return result

    # [ILU override] GLM padded proposer — use the scheduled successor for discarded rows.
    drafter.prepare_next_token_ids_padded = prepare_padded
    # [ILU override] GLM proposer — confirm completion of a real draft forward.
    drafter.propose = record_draft
    # [ILU override] GPUModelRunner.sample_tokens — send confirmation with its batch.
    runner.sample_tokens = sample_tokens
    runner._ilu_glm_draft_hooks = True
