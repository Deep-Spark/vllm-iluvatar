from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

from tests.conftest import requires_corex30
from vllm_iluvatar.models.deepseek_v41.model import IluDeepseekV41ForCausalLM
from vllm_iluvatar.models.deepseek_v41.model_state import IluDeepseekV41ModelState
from vllm_iluvatar.models.deepseek_v41.perf.ivcore30.model_state import (
    CQModelState,
    RejectionSampler,
    Sampler,
)


def make_runner():
    rejection = RejectionSampler.__new__(RejectionSampler)
    rejection.use_block_verification = False
    original = Mock(return_value="original")
    original._cq_target_sampling = False
    return SimpleNamespace(
        sampler=Sampler.__new__(Sampler),
        rejection_sampler=rejection,
        adaptive_verification=None,
        batch_sharder=None,
        sample=original,
        model=SimpleNamespace(lm_head=SimpleNamespace(weight=torch.empty(1))),
    )


def test_model_state_is_scoped_to_registered_class():
    from vllm_iluvatar.models.deepseek_v41.perf.ivcore30.target import CQForCausalLM

    assert CQForCausalLM.get_model_state_cls() is CQModelState
    assert IluDeepseekV41ForCausalLM.get_model_state_cls() is IluDeepseekV41ModelState


@requires_corex30
@pytest.mark.parametrize(
    "requests,rows",
    [(1, 1), (16, 16), (17, 17), (20, 120), (10, 60)],
)
def test_instance_sampling(monkeypatch, requests, rows):
    pytest.importorskip("dsv41_kernels.ivcore30")
    from vllm_iluvatar.models.deepseek_v41.perf.ivcore30 import target_greedy as module

    runner, other = make_runner(), make_runner()
    original = runner.sample
    get_handle = Mock()
    attempt = Mock(return_value="specialized")
    monkeypatch.setattr(module, "get_handle", get_handle)
    monkeypatch.setattr(module, "try_sample_target_greedy", attempt)
    state = CQModelState.__new__(CQModelState)
    state.configure_cq_target_sampling(runner)
    state.configure_cq_target_sampling(runner)
    get_handle.assert_not_called()
    assert runner._cq_target_greedy is not None
    assert not hasattr(other, "_cq_target_greedy")
    batch = SimpleNamespace(num_reqs=requests, logits_indices=torch.arange(rows))
    assert runner.sample(None, batch, None) == "specialized"
    attempt.assert_called_once_with(runner, None, batch, None)
    attempt.return_value = None
    assert runner.sample(None, batch, "grammar") == "original"
    original.assert_called_with(None, batch, "grammar")
    assert other.sample(None, batch, None) == "original"


@pytest.mark.parametrize(
    "option", ["block", "watermark", "adaptive", "sharder", "projection"]
)
def test_alternative_sampling_stays_on_runner(option):
    runner = make_runner()
    if option == "block":
        runner.rejection_sampler.use_block_verification = True
    elif option == "watermark":

        class CustomSampler(Sampler):
            pass

        runner.sampler = CustomSampler.__new__(CustomSampler)
    elif option == "adaptive":
        runner.adaptive_verification = object()
    elif option == "sharder":
        runner.batch_sharder = object()
    else:
        runner._ilu_dp_vocab_projection = object()
    original = runner.sample
    CQModelState.__new__(CQModelState).configure_cq_target_sampling(runner)
    assert runner.sample is original


@requires_corex30
def test_target_greedy_fastpath_accepts_oot_ilu_logits_processor_and_rejects_subclass(
    default_vllm_config,
):
    pytest.importorskip("dsv41_kernels.ivcore30")
    import numpy as np
    from vllm.model_executor.layers.logits_processor import LogitsProcessor
    from vllm.model_executor.layers.vocab_parallel_embedding import (
        UnquantizedEmbeddingMethod,
    )

    from vllm_iluvatar.model_executor.layers.logits_processor import (
        IluLogitsProcessor,
    )
    from vllm_iluvatar.models.deepseek_v41.perf.ivcore30.target_greedy import (
        can_use_target_greedy_fastpath,
    )

    assert type(LogitsProcessor(129280)) is IluLogitsProcessor

    if not torch.cuda.is_available():
        pytest.skip("CUDA required for tensor device check")
    device = torch.device("cuda", 0)
    hidden = torch.zeros((4, 5120), dtype=torch.bfloat16, device=device)
    weight = torch.zeros((256, 5120), dtype=torch.bfloat16, device=device)
    lm_head = SimpleNamespace(
        tp_size=1,
        bias=None,
        quant_method=UnquantizedEmbeddingMethod(),
        weight=weight,
    )
    sampler = SimpleNamespace(
        compute_nans=False,
        return_sampling_mask=False,
        trace_replay_state=None,
        needs_logits_processing=np.zeros(4, dtype=bool),
        sampling_states=SimpleNamespace(
            temperature=SimpleNamespace(np=np.zeros(4, dtype=np.float32))
        ),
        get_logprobs_dims=lambda idx: None,
    )
    batch = SimpleNamespace(
        has_structured_output_reqs=False,
        num_reqs=2,
        logits_indices=torch.tensor([0, 1], dtype=torch.int32, device=device),
        idx_mapping_np=np.array([0, 1], dtype=np.int32),
        num_draft_tokens=0,
    )
    runner = SimpleNamespace(
        is_last_pp_rank=True,
        batch_sharder=None,
        model_config=SimpleNamespace(is_encoder_decoder=False),
        model=SimpleNamespace(
            lm_head=lm_head,
            logits_processor=LogitsProcessor(256),
        ),
        sampler=sampler,
        rejection_sampler=None,
    )
    assert can_use_target_greedy_fastpath(runner, hidden, batch, None)

    runner.model.logits_processor.org_vocab_size = 240
    batch.logits_indices = torch.zeros(64, dtype=torch.int32, device=device)
    assert not can_use_target_greedy_fastpath(runner, hidden, batch, None)
    batch.num_reqs = 64
    assert can_use_target_greedy_fastpath(runner, hidden, batch, None)
    batch.logits_indices = torch.zeros(65, dtype=torch.int32, device=device)
    batch.num_reqs = 65
    assert not can_use_target_greedy_fastpath(runner, hidden, batch, None)
    runner.model.logits_processor.org_vocab_size = 256
    assert can_use_target_greedy_fastpath(runner, hidden, batch, None)

    # A2: unaligned lm_head.weight (% 64 != 0) must return False cleanly instead of crashing kernel
    w_slab = torch.zeros((256 * 5120 + 8,), dtype=torch.bfloat16, device=device)
    lm_head.weight = w_slab[8:].view(256, 5120)
    assert not can_use_target_greedy_fastpath(runner, hidden, batch, None)
    lm_head.weight = weight

    class CustomLogitsProcessor(IluLogitsProcessor):
        pass

    runner.model.logits_processor = CustomLogitsProcessor(256)
    assert not can_use_target_greedy_fastpath(runner, hidden, batch, None)


@requires_corex30
@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires a CQ GPU")
def test_dense_target_buffer_reserved_once_and_scoped():
    pytest.importorskip("dsv41_kernels.ivcore30")
    from vllm_iluvatar.models.deepseek_v41.perf.ivcore30.target_greedy import (
        _TargetGreedyState,
    )

    device = torch.device("cuda", torch.cuda.current_device())
    first, second = _TargetGreedyState(), _TargetGreedyState()
    expected = 256 * (5120 + 129280) * 2 + 256 * 8
    assert first.reserve_dense(device, 129280) == expected
    assert first.reserve_dense(device, 129280) == 0
    # Indexless torch.device("cuda") must normalize to current_device() and hit the same entry
    assert first.reserve_dense(torch.device("cuda"), 129280) == 0
    assert second.reserve_dense(torch.device("cuda"), 129280) == expected
    assert device.index in second._dense_bufs
    first.close()
    assert not first._dense_bufs
    assert device.index in second._dense_bufs
    second.close()
