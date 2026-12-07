# SPDX-License-Identifier: Apache-2.0
"""Real prefill conv parity with additional storage for decode's MTP slots."""

import pytest
import torch

from vllm_iluvatar.model_executor.layers.mamba.ops.ilu_causal_conv1d import (
    causal_conv1d_fn,
)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="Requires Iluvatar GPU")
@pytest.mark.parametrize("initial", [False, True])
@pytest.mark.parametrize("length", [1, 2, 25, 4353])
def test_prefill_math_and_history_ignore_extra_speculative_storage(initial, length):
    torch.manual_seed(42)
    dim = 32
    x = torch.randn(length, dim, device="cuda", dtype=torch.bfloat16).T
    weights = torch.randn(dim, 4, device="cuda", dtype=torch.float32)
    normal = torch.randn(2, dim, 3, device="cuda", dtype=x.dtype)
    extended = torch.full((2, dim, 6), 17, device="cuda", dtype=x.dtype)
    extended[:, :, :3].copy_(normal)
    query = torch.tensor([0, length], device="cuda", dtype=torch.int32)
    indices = torch.tensor([1], device="cuda", dtype=torch.int32)
    initialized = torch.tensor([initial], device="cuda", dtype=torch.bool)

    outputs = [
        causal_conv1d_fn(
            x,
            weights,
            None,
            state,
            query,
            cache_indices=indices,
            has_initial_state=initialized,
            activation="silu",
        )
        for state in [normal, extended]
    ]

    torch.testing.assert_close(outputs[0], outputs[1], atol=0, rtol=0)
    torch.testing.assert_close(normal, extended[:, :, :3], atol=0, rtol=0)
    assert torch.all(extended[:, :, 3:] == 17).item()
