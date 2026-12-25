# SPDX-License-Identifier: Apache-2.0
"""Minimal counterexample and reference unit test for full-vocab Top-1 extraction."""

from __future__ import annotations

import math

import torch

from tests.models.qwen4_exp.verification.worker_ext import (
    extract_full_vocab_metrics,
)


def _old_buggy_top1(logits_row: torch.Tensor, target_token: int, temperature: float):
    """Reproduces the buggy custom-ID max logic."""
    lp = torch.log_softmax(logits_row.double() / temperature, dim=-1)
    custom = {target_token, (target_token + 1) % 2}
    return min(custom, key=lambda t: (-float(lp[t].item()), t))


def test_counterexample_target_custom_and_sampled_not_top1():
    org_vocab_size = 16
    padded_vocab_size = 20
    # Construct logits where:
    # - target token = 5 (logit 1.0)
    # - custom token = (5+1)%2 = 0 (logit 2.0)
    # - sampled token = 7 (logit 3.0)
    # - true full-vocab argmax = 13 (logit 6.5)
    # - padded vocab token 18 (logit 99.0, MUST be ignored!)
    logits = torch.full((padded_vocab_size,), -10.0, dtype=torch.float32)
    logits[5] = 1.0
    logits[0] = 2.0
    logits[7] = 3.0
    logits[13] = 6.5
    logits[18] = 99.0
    temperature = 0.6

    buggy_top1 = _old_buggy_top1(logits[:org_vocab_size], 5, temperature)
    assert buggy_top1 == 0  # Wrong! Misses true argmax 13.

    metrics = extract_full_vocab_metrics(
        logits,
        target_token_id=5,
        temperature=temperature,
        org_vocab_size=org_vocab_size,
    )
    assert metrics["vocab_size"] == org_vocab_size
    assert metrics["global_argmax_id"] == 13
    assert metrics["global_argmax_id_f32"] == 13
    assert metrics["tie_count_f64"] == 1

    ref_lp = torch.log_softmax(logits[:org_vocab_size].double() / temperature, dim=-1)
    assert math.isclose(
        metrics["target_logprob_f64"], float(ref_lp[5].item()), rel_tol=0, abs_tol=1e-12
    )
    assert math.isclose(
        metrics["global_argmax_logprob_f64"],
        float(ref_lp[13].item()),
        rel_tol=0,
        abs_tol=1e-12,
    )


def test_tie_breaking_prefers_smallest_token_id():
    logits = torch.zeros(12, dtype=torch.float32)
    logits[4] = 5.0
    logits[9] = 5.0
    m = extract_full_vocab_metrics(logits, target_token_id=1, temperature=0.6)
    assert m["global_argmax_id"] == 4
    assert m["tie_count_f64"] == 2


def test_tp_shard_offset_and_padded_vocab_reduction():
    tp = 4
    shard_size = 8
    org_vocab_size = 29  # 3 padded slots on rank 3
    torch.manual_seed(0)
    shards = [torch.randn(shard_size, dtype=torch.float32) for _ in range(tp)]
    shards[2][5] = 10.0  # global ID = 2 * 8 + 5 = 21
    shards[3][7] = 50.0  # global ID = 31 >= org_vocab_size, padded!

    full = torch.cat(shards, dim=0)
    m = extract_full_vocab_metrics(
        full, target_token_id=0, temperature=0.6, org_vocab_size=org_vocab_size
    )
    # Independent shard-by-shard TP reduction skipping padded tail:
    best_val, best_id = -float("inf"), -1
    for r, sh in enumerate(shards):
        valid_end = min(shard_size, max(0, org_vocab_size - r * shard_size))
        if valid_end <= 0:
            continue
        val, local_id = torch.max(sh[:valid_end].double() / 0.6, dim=0)
        gid = r * shard_size + int(local_id.item())
        if float(val.item()) > best_val or (
            float(val.item()) == best_val and gid < best_id
        ):
            best_val, best_id = float(val.item()), gid
    assert best_id == 21
    assert m["global_argmax_id"] == best_id


if __name__ == "__main__":
    test_counterexample_target_custom_and_sampled_not_top1()
    test_tie_breaking_prefers_smallest_token_id()
    test_tp_shard_offset_and_padded_vocab_reduction()
    print("ALL TOP1 COUNTEREXAMPLE TESTS PASSED")
