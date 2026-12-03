from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

pytest.importorskip("dsv41_kernels.ivcore30")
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
        (65, {}),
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


def test_sharded_vocab_accepts_oot_ilu_logits_processor_and_rejects_subclass(
    default_vllm_config,
    monkeypatch,
):
    from vllm.model_executor.layers.logits_processor import LogitsProcessor
    from vllm.model_executor.layers.vocab_parallel_embedding import (
        ParallelLMHead,
        UnquantizedEmbeddingMethod,
    )

    from vllm_iluvatar.model_executor.layers.logits_processor import (
        IluLogitsProcessor,
    )
    from vllm_iluvatar.models.deepseek_v41.perf import sharded_vocab

    assert type(LogitsProcessor(128)) is IluLogitsProcessor

    head = ParallelLMHead.__new__(ParallelLMHead)
    nn_mod = torch.nn.Module
    nn_mod.__init__(head)
    head.quant_method = UnquantizedEmbeddingMethod()
    head.weight = torch.empty((129280, 5120), dtype=torch.bfloat16)

    group = SimpleNamespace(world_size=8, rank_in_group=0)
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: True)
    monkeypatch.setattr(
        "vllm.distributed.get_dp_group", lambda: group
    )
    reached_preflight = []

    def fake_preflight(*args, **kwargs):
        reached_preflight.append(True)
        return False

    monkeypatch.setattr(sharded_vocab, "preflight", fake_preflight)

    class FakeCUDA(torch.Tensor):
        @property
        def is_cuda(self):
            return True

    hidden = torch.empty((10, 5120), dtype=torch.bfloat16).as_subclass(FakeCUDA)
    head.weight = head.weight.as_subclass(FakeCUDA)

    spec = SimpleNamespace(
        num_speculative_steps=5,
        _d2t_scatter_index=None,
        _draft_vocab=None,
        draft_tokens=torch.empty((4, 5), dtype=torch.int64),
        input_buffers=SimpleNamespace(input_ids=torch.zeros(8, dtype=torch.int32)),
        vllm_config=SimpleNamespace(
            parallel_config=SimpleNamespace(enable_expert_parallel=True)
        ),
        model=SimpleNamespace(
            lm_head=head,
            logits_processor=LogitsProcessor(129280),
            get_draft_vocab_shard=lambda: (0, 0),
            model=SimpleNamespace(
                markov_head=SimpleNamespace(
                    markov_w1=SimpleNamespace(
                        weight=torch.empty((129280, 256), dtype=torch.bfloat16)
                    )
                )
            ),
        ),
    )

    sharded_vocab.sample(spec, hidden, 2, sampler=SimpleNamespace())
    assert len(reached_preflight) == 1

    class CustomLogitsProcessor(IluLogitsProcessor):
        pass

    reached_preflight.clear()
    spec.model.logits_processor = CustomLogitsProcessor(129280)
    assert not sharded_vocab.sample(spec, hidden, 2, sampler=SimpleNamespace())
    assert len(reached_preflight) == 0
