# SPDX-License-Identifier: Apache-2.0
"""Check DSpark draft selection and compare GPU samples to the vLLM reference."""

from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch
from conftest import requires_corex30

from vllm_iluvatar.v1.worker.gpu.spec_decode.dspark import speculator as impl


@requires_corex30
@pytest.mark.parametrize("use_fp64", [False, True])
def test_probabilistic_drafts_match_vllm_per_token_noise(monkeypatch, use_fp64):
    from vllm.distributed import parallel_state
    from vllm.v1.worker.gpu.spec_decode.dspark.speculator import DSparkSpeculator

    monkeypatch.setenv("VLLM_ILU_DSPARK_FUSED_MARKOV", "1")
    single_rank = SimpleNamespace(world_size=1, rank_in_group=0)
    monkeypatch.setattr(parallel_state, "_TP", single_rank)
    monkeypatch.setattr(parallel_state, "_PP", single_rank)
    n, steps, vocab = 16, 5, 1024
    rows = torch.arange(n, device="cuda", dtype=torch.int32)
    flat = torch.arange(n * steps, device="cuda")
    hidden = torch.zeros((n * steps, vocab), device="cuda", dtype=torch.bfloat16)
    bias = torch.zeros_like(hidden[:n])
    embedding = torch.nn.Embedding(vocab, 256, device="cuda", dtype=torch.bfloat16)
    model = SimpleNamespace(
        model=SimpleNamespace(markov_head=SimpleNamespace(markov_w1=embedding)),
        compute_draft_logits_local=lambda h: h,
        compute_draft_logits=lambda h: h,
        get_draft_vocab_shard=lambda: (0, 0),
        markov_embed=embedding,
        markov_bias_local=lambda ids: bias,
        markov_bias=lambda ids: bias,
        map_draft_to_target=lambda ids: ids,
    )

    def make_state():
        state = SimpleNamespace(
            model=model,
            _draft_topk=None,
            _d2t_scatter_index=None,
            _step_cols=torch.arange(steps, device="cuda", dtype=torch.int32),
            _maybe_predict_acceptance=lambda *args: None,
            max_num_reqs=n,
            num_speculative_steps=steps,
            sample_indices=flat,
            sample_idx_mapping=rows.repeat_interleave(steps),
            sample_pos=flat + 400,
            input_buffers=SimpleNamespace(input_ids=rows),
            _anchor_idx=rows.long(),
            draft_logits=torch.full_like(hidden.view(n, steps, vocab), torch.nan),
            draft_tokens=flat.view(n, steps).clone(),
            temperature=(rows % 3).float() * 0.5,
            seeds=rows.long() + 42,
            use_confidence_head=False,
            draft_watermarker=None,
            use_local_argmax_reduction=False,
            use_fp64_gumbel=use_fp64,
            vocab_size=vocab,
        )
        state._sample_logits = DSparkSpeculator._sample_logits.__get__(state)
        return state

    expected, actual = make_state(), make_state()
    reference = getattr(
        DSparkSpeculator,
        "_ilu_community_sample_sequential",
        DSparkSpeculator._sample_sequential,
    )
    assert reference is not impl.sample_sequential
    reference(expected, n, hidden)
    impl.sample_sequential(actual, n, hidden)
    assert torch.equal(actual.draft_tokens, expected.draft_tokens)
    assert torch.equal(actual.draft_logits, expected.draft_logits)


def test_acceptance_estimator_observes_every_draft_step():
    original = Mock()
    state = SimpleNamespace(
        _draft_topk=None,
        use_acceptance_estimator=True,
        _ilu_community_sample_sequential=original,
    )
    hidden = torch.empty(1)
    impl.sample_sequential(state, 1, hidden)
    original.assert_called_once_with(1, hidden)


@pytest.mark.parametrize("arch", ["ivcore30", "ivcore11"])
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32, torch.float16])
@pytest.mark.parametrize(
    "layout", ["dense", "fp32_bias", "broadcast_bias", "strided_bias", "broadcast_base"]
)
@pytest.mark.parametrize("confidence", [False, True])
@pytest.mark.parametrize("full_logits", [False, True])
def test_sequential_selection_and_fallbacks(
    monkeypatch, arch, dtype, layout, confidence, full_logits
):
    monkeypatch.setattr(impl, "cuda_arch", arch)
    generator = torch.Generator().manual_seed(73)

    def random(*shape):
        return torch.randn(*shape, generator=generator).to(dtype)

    embedding, projection, bias_weight = random(31, 8), random(8, 31), random(8, 31)
    hidden = random(40, 8)
    fused_calls = []
    gather_calls = []

    def fused(base, bias, start, valid_cols):
        # Enforce the native input contract so unsupported layouts must take
        # the original path, rather than silently passing via this CPU oracle.
        assert base.shape == bias.shape and base.dtype == bias.dtype
        assert base.dtype in (torch.bfloat16, torch.float32)
        assert base.stride(1) == bias.stride(1) == 1
        assert base.stride(0) >= base.shape[1]
        assert bias.stride(0) >= bias.shape[1]
        fused_calls.append(base.shape[0])
        values, ids = (base + bias)[:, :valid_cols].max(-1)
        return torch.stack((values.float(), (ids + start).float()), dim=-1)

    monkeypatch.setattr(impl, "_get_add_argmax_pairs", lambda: fused)
    monkeypatch.setattr(impl, "get_tensor_model_parallel_world_size", lambda: 1)

    def gather(logits, vocab, padding):
        gather_calls.append(logits.shape[0])
        return logits[:, :vocab]

    monkeypatch.setattr(impl, "gather_vocab_parallel_logits", gather)
    monkeypatch.setattr(
        impl,
        "vocab_parallel_argmax",
        lambda x, start, p: x[:, : x.shape[1] - p].argmax(-1) + start,
    )

    def project(hidden):
        result = hidden @ projection
        return result[:1].expand_as(result) if layout == "broadcast_base" else result

    def bias(hidden):
        result = hidden @ bias_weight
        if layout == "fp32_bias":
            return result.float()
        if layout == "broadcast_bias":
            return result[:1]
        if layout == "strided_bias":
            return torch.stack((result, result), -1).flatten(-2)[:, ::2]
        return result

    model = SimpleNamespace(
        prefer_full_gather_for_small_batches=True,
        compute_draft_logits_local=project,
        get_draft_vocab_shard=lambda: (0, 0),
        markov_embed=lambda ids: embedding[ids],
        markov_bias_local=bias,
        map_draft_to_target=lambda ids: (ids * 7 + 3) % 31,
        compute_confidence=lambda h, e: (h.float() + e.float()).sum(-1),
    )

    def state(local):
        owner = SimpleNamespace(
            _draft_topk=None,
            model=model,
            num_speculative_steps=5,
            sample_indices=torch.arange(40),
            _d2t_scatter_index=None,
            vocab_size=31,
            sample_idx_mapping=torch.arange(40),
            sample_pos=torch.arange(40),
            use_confidence_head=confidence,
            input_buffers=SimpleNamespace(input_ids=torch.arange(8)),
            _anchor_idx=torch.arange(8),
            draft_logits=torch.empty(0) if full_logits else None,
            use_local_argmax_reduction=local,
            draft_tokens=torch.full((8, 5), -7),
            draft_token_confidence_probs=torch.full((8, 5), -7.0),
        )
        owner._sample_logits = lambda logits, *args: model.map_draft_to_target(
            logits.argmax(-1)
        )
        return owner

    control, candidate = state(False), state(True)
    for requests in [4, 1, 7, 8, 4]:
        indices = torch.randperm(40, generator=generator)
        anchors = torch.randperm(8, generator=generator)
        input_ids = torch.randint(31, (8,), generator=generator)
        for owner in (control, candidate):
            owner.sample_indices.copy_(indices)
            owner._anchor_idx.copy_(anchors)
            owner.input_buffers.input_ids.copy_(input_ids)
            prior_gathers = len(gather_calls)
            impl.sample_sequential(owner, requests, hidden)
            if arch == "ivcore30" and requests < 8:
                # Low CQ batches must restore full gather, not merely fall
                # back from the fused kernel to the old local reduction.
                assert len(gather_calls) - prior_gathers == 5
        assert torch.equal(control.draft_tokens, candidate.draft_tokens)
        assert torch.equal(
            control.draft_token_confidence_probs, candidate.draft_token_confidence_probs
        )
    if layout == "dense" and dtype != torch.float16 and not full_logits:
        expected = (
            [8] * 5
            if arch == "ivcore30"
            else [4] * 5 + [1] * 5 + [7] * 5 + [8] * 5 + [4] * 5
        )
        assert fused_calls == expected
    if (
        full_logits
        or layout in ("strided_bias", "broadcast_base")
        or dtype == torch.float16
    ):
        assert not fused_calls


def test_non_v41_small_batch_keeps_local_argmax(monkeypatch):
    monkeypatch.setattr(impl, "cuda_arch", "ivcore30")
    calls = []

    def fused(base, bias, start, padding):
        calls.append(base.shape[0])
        return torch.ones(base.shape[0], dtype=torch.int64)

    monkeypatch.setattr(impl, "add_bias_vocab_parallel_argmax", fused)
    model = SimpleNamespace(
        compute_draft_logits_local=lambda hidden: torch.zeros((len(hidden), 3)),
        get_draft_vocab_shard=lambda: (0, 0),
        markov_embed=lambda ids: ids,
        markov_bias_local=lambda ids: torch.zeros((len(ids), 3)),
        map_draft_to_target=lambda ids: ids,
    )
    state = SimpleNamespace(
        _draft_topk=None,
        model=model,
        num_speculative_steps=1,
        sample_indices=torch.arange(4),
        sample_idx_mapping=torch.arange(4),
        sample_pos=torch.arange(4),
        _d2t_scatter_index=None,
        vocab_size=3,
        use_confidence_head=False,
        input_buffers=SimpleNamespace(input_ids=torch.zeros(4, dtype=torch.int64)),
        _anchor_idx=torch.arange(4),
        draft_logits=None,
        use_local_argmax_reduction=True,
        draft_tokens=torch.empty((4, 1), dtype=torch.int64),
    )
    impl.sample_sequential(state, 4, torch.zeros((4, 2)))
    assert calls == [4]
    assert torch.equal(state.draft_tokens, torch.ones_like(state.draft_tokens))


def test_greedy_argmax_with_older_ixformer(monkeypatch):
    monkeypatch.setattr(impl, "_get_add_argmax_pairs", lambda: None)
    monkeypatch.setattr(impl, "get_tensor_model_parallel_world_size", lambda: 1)
    base = torch.tensor([[1, 3, 3, 99], [2, 1, 0, 99]], dtype=torch.bfloat16)
    actual = impl.add_bias_vocab_parallel_argmax(base, torch.zeros_like(base), 32, 1)
    assert actual.tolist() == [33, 32]


@requires_corex30
@pytest.mark.parametrize("rows", [1, 8, 17])
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_add_bias_argmax_on_strided_logits(monkeypatch, rows, dtype):
    monkeypatch.setattr(impl, "get_tensor_model_parallel_world_size", lambda: 1)
    generator = torch.Generator(device="cuda").manual_seed(17)
    base = torch.randn((rows, 3, 129), generator=generator, device="cuda", dtype=dtype)[
        :, 1
    ]
    bias = torch.randn_like(base)
    # Highest padded score must be ignored; the first tied valid ID must win.
    base[:, -1] = 256
    base[:, 31:33] = 64
    bias[:, 31:33] = 0
    actual = impl.add_bias_vocab_parallel_argmax(base, bias, 32768, 1)
    expected = (base + bias)[:, :-1].argmax(-1) + 32768
    assert torch.equal(actual, expected)


@pytest.mark.parametrize("requests", (1, 4))
def test_bounded_greedy_uses_full_tp1_vocabulary_at_low_concurrency(
    monkeypatch, requests
):
    monkeypatch.setattr(impl, "cuda_arch", "ivcore30")
    vocab, steps = 64, 5
    generator = torch.Generator().manual_seed(27)
    logits = torch.randn(requests, steps, vocab, generator=generator).bfloat16()
    bias = torch.randn(vocab, vocab, generator=generator).bfloat16()
    anchors = torch.arange(requests)
    expected = []
    previous = anchors
    for index in range(steps):
        previous = (logits[:, index] + bias[previous]).argmax(-1)
        expected.append(previous)
    expected = torch.stack(expected, dim=1)

    def bounded(scores, ids):
        torch.testing.assert_close(scores, logits)
        assert torch.equal(ids, anchors)
        return expected

    model = SimpleNamespace(
        prefer_full_gather_for_small_batches=True,
        _greedy_markov_weight=True,
        can_use_greedy_bounds=lambda scores: scores.is_contiguous(),
        compute_draft_logits_local=lambda _: logits.flatten(0, 1),
        get_draft_vocab_shard=lambda: (0, 0),
        markov_bias_local=lambda _: pytest.fail("unexpected full projection"),
        bounded_greedy_ids=bounded,
    )
    owner = SimpleNamespace(
        model=model,
        _draft_topk=None,
        _d2t_scatter_index=None,
        use_local_argmax_reduction=True,
        use_confidence_head=False,
        draft_logits=None,
        draft_tokens=torch.full_like(expected, -1),
        input_buffers=SimpleNamespace(input_ids=anchors),
        sample_indices=torch.arange(requests * steps),
        _anchor_idx=anchors,
        num_speculative_steps=steps,
        vocab_size=vocab,
    )
    impl.sample_sequential(owner, requests, logits.flatten(0, 1))
    assert torch.equal(owner.draft_tokens, expected)


def test_replicated_draft_replays_backbone_then_samples(monkeypatch):
    from vllm.config import CUDAGraphMode

    monkeypatch.setenv("VLLM_ILU_DSPARK_BACKBONE_CG", "1")
    monkeypatch.setattr(impl, "get_pp_group", lambda: SimpleNamespace(world_size=1))

    from vllm_iluvatar.v1.worker.gpu.spec_decode.dflash import speculator as flash

    class DSparkSpeculator:
        _ilu_try_init_eager_graph = impl.try_init_backbone_graph

    owner = DSparkSpeculator()
    owner.speculative_config = SimpleNamespace(enforce_eager=True)
    owner.draft_model_config = SimpleNamespace(get_hidden_size=lambda: 4)
    owner.max_num_tokens, owner.num_query_per_req = 12, 6
    owner.device, owner.dtype = "cpu", torch.bfloat16
    events = []
    manager = SimpleNamespace(
        cudagraph_mode=CUDAGraphMode.FULL,
        capture=lambda: events.append(("capture", owner._ilu_capturing_backbone_cg)),
        run_fullgraph=lambda desc: events.append(("replay", desc.num_tokens)),
    )

    def init(obj, mode):
        assert mode == CUDAGraphMode.FULL
        obj.query_cudagraph_manager = manager

    owner._sample_sequential = lambda n, h: events.append(("sample", n, h.shape))
    flash.make_init_cudagraph_manager(init)(owner, CUDAGraphMode.FULL)
    manager.capture()
    assert not owner._ilu_capturing_backbone_cg
    owner._ilu_community_propose = lambda *args: manager.run_fullgraph(
        SimpleNamespace(num_tokens=12)
    )
    for live in (2, 1):
        impl.propose(owner, SimpleNamespace(num_reqs=live), None, None, None, None)
    assert events == [
        ("capture", True),
        ("replay", 12),
        ("sample", 2, (12, 4)),
        ("replay", 12),
        ("sample", 1, (12, 4)),
    ]


def test_backbone_graph_respects_upstream_eager_fallback(monkeypatch):
    from vllm.config import CUDAGraphMode

    from vllm_iluvatar.v1.worker.gpu.spec_decode.dflash import speculator as flash

    monkeypatch.setenv("VLLM_ILU_DSPARK_BACKBONE_CG", "1")
    monkeypatch.setattr(impl, "get_pp_group", lambda: SimpleNamespace(world_size=1))

    class Draft:
        _ilu_try_init_eager_graph = impl.try_init_backbone_graph

    owner = Draft()
    owner.speculative_config = SimpleNamespace(enforce_eager=True)
    manager = SimpleNamespace(cudagraph_mode=CUDAGraphMode.NONE)
    init = Mock(
        side_effect=lambda obj, mode: setattr(obj, "query_cudagraph_manager", manager)
    )
    flash.make_init_cudagraph_manager(init)(owner, CUDAGraphMode.FULL)
    init.assert_called_once_with(owner, CUDAGraphMode.FULL)
    assert not hasattr(owner, "_ilu_head_hidden_buf")
    assert not hasattr(manager, "run_fullgraph")
