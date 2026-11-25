from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

pytest.importorskip("dsv41_kernels.dspark.bounded_markov")
from vllm_iluvatar.models.deepseek_v41.perf import dspark


def speculator():
    return SimpleNamespace(
        draft_logits=None,
        _draft_topk=None,
        use_confidence_head=False,
        use_acceptance_estimator=False,
        num_speculative_steps=5,
        model=Mock(),
    )


@pytest.mark.parametrize(
    "rows,change",
    [
        (0, {}),
        (17, {}),
        (20, {}),
        (4, {"draft_logits": torch.empty(1)}),
        (4, {"_draft_topk": 8}),
        (4, {"use_confidence_head": True}),
        (4, {"use_acceptance_estimator": True}),
    ],
)
def test_ineligible_requests_keep_existing_sampler(monkeypatch, rows, change):
    spec = speculator()
    vars(spec).update(change)
    shard = Mock()
    monkeypatch.setattr(dspark, "sample_sharded_vocab", shard)
    sampler = Mock()
    assert not dspark._sample_small_greedy(sampler, spec, None, rows)
    shard.assert_not_called()
    sampler.sample.assert_not_called()
    spec.model.compute_draft_logits_local.assert_not_called()


@pytest.mark.parametrize("sharded", [True, False])
def test_sharded_capture_and_replicated_fallback(monkeypatch, sharded):
    spec = speculator()
    sampler = Mock()
    sampler.sample.return_value = True
    hidden = torch.zeros((15, 2))
    logits = torch.arange(15 * 7).view(15, 7)
    spec.model.compute_draft_logits_local.return_value = logits
    shard = Mock(return_value=sharded)
    monkeypatch.setattr(dspark, "sample_sharded_vocab", shard)
    assert dspark._sample_small_greedy(sampler, spec, hidden, 3)
    shard.assert_called_once_with(spec, hidden, 3, sampler=sampler)
    if sharded:
        spec.model.compute_draft_logits_local.assert_not_called()
        sampler.sample.assert_not_called()
    else:
        spec.model.compute_draft_logits_local.assert_called_once_with(hidden)
        actual, reshaped_logits, rows = sampler.sample.call_args.args
        assert actual is spec and rows == 3
        torch.testing.assert_close(reshaped_logits, logits.view(3, 5, 7))
