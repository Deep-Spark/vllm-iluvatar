# SPDX-License-Identifier: Apache-2.0
"""Exercise the upstream MRV2 Mamba update on CoreX without a dtype shim."""

import pytest
import torch
from vllm.v1.worker.gpu.model_states.mamba_hybrid import MambaHybridModelState


@pytest.mark.parametrize(
    ("sampled", "expected"),
    [
        (0, [1, 9, 1, 9]),  # Non-last PP rank with an unfinished prefill.
        (3, [3, 9, 3, 9]),
        ([0, 7, 3], [3, 9, 1, 9]),  # Ignore the filtered row, clamp 0 to 1.
    ],
)
def test_mamba_postprocess_int32_mapping(cuda_device, sampled, expected):
    state = object.__new__(MambaHybridModelState)
    state.num_accepted_tokens_gpu = torch.full(
        (4,), 9, dtype=torch.int32, device=cuda_device
    )
    state._align_mode = False
    state.recoverssm = None
    state._mamba_ctx = None
    mapping = torch.tensor([2, -1, 0], dtype=torch.int32, device=cuda_device)
    if isinstance(sampled, list):
        sampled = torch.tensor(sampled, dtype=torch.int32, device=cuda_device)

    state.postprocess_state(mapping, sampled)

    torch.testing.assert_close(
        state.num_accepted_tokens_gpu,
        torch.tensor(expected, dtype=torch.int32, device=cuda_device),
    )
