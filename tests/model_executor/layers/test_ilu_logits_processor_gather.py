# SPDX-License-Identifier: Apache-2.0
"""Regression tests for IluLogitsProcessor._gather_rank_pairs (CPU/ivcore11/ivcore30)."""

from __future__ import annotations

import torch

from vllm_iluvatar.model_executor.layers import logits_processor as lp_mod


def test_gather_rank_pairs_honors_out_of_place_all_reduce_during_capture(monkeypatch):
    """During CUDA graph capture, _gather_rank_pairs must return all_reduce's output."""
    batch, tp_size = 4, 2
    local_pair = torch.tensor(
        [[1.5, 10.0], [2.5, 20.0], [3.5, 30.0], [4.5, 40.0]], dtype=torch.float32
    )
    peer_pair = torch.tensor(
        [[9.0, 99.0], [8.0, 88.0], [7.0, 77.0], [6.0, 66.0]], dtype=torch.float32
    )

    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: True)
    monkeypatch.setattr(lp_mod, "get_tensor_model_parallel_rank", lambda: 0)

    def out_of_place_all_reduce(flat: torch.Tensor) -> torch.Tensor:
        out = flat.clone()
        out.view(batch, tp_size, 2)[:, 1, :].copy_(peer_pair)
        return out

    monkeypatch.setattr(
        lp_mod, "tensor_model_parallel_all_reduce", out_of_place_all_reduce
    )

    gathered = lp_mod.IluLogitsProcessor._gather_rank_pairs(local_pair, tp_size)
    assert gathered.shape == (batch, tp_size, 2)
    torch.testing.assert_close(gathered[:, 0, :], local_pair, rtol=0, atol=0)
    torch.testing.assert_close(gathered[:, 1, :], peer_pair, rtol=0, atol=0)


def test_gather_rank_pairs_uses_all_gather_outside_capture(monkeypatch):
    batch, tp_size = 3, 2
    local_pair = torch.tensor([[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]], dtype=torch.float32)
    peer_pair = torch.tensor(
        [[7.0, 8.0], [9.0, 10.0], [11.0, 12.0]], dtype=torch.float32
    )

    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
    monkeypatch.setattr(
        lp_mod,
        "tensor_model_parallel_all_gather",
        lambda t, dim=-1: torch.cat([t, peer_pair], dim=dim),
    )

    gathered = lp_mod.IluLogitsProcessor._gather_rank_pairs(local_pair, tp_size)
    assert gathered.shape == (batch, tp_size, 2)
    torch.testing.assert_close(gathered[:, 0, :], local_pair, rtol=0, atol=0)
    torch.testing.assert_close(gathered[:, 1, :], peer_pair, rtol=0, atol=0)
