"""Sampler/dummy phase contracts without GPU or process-group initialization."""

from types import SimpleNamespace

import pytest
import torch
import torch.nn.functional as F
from vllm.model_executor.layers.logits_processor import LogitsProcessor

from vllm_iluvatar.distributed import dp_vocab_projection as impl


@pytest.fixture
def harness(monkeypatch):
    def original(processor, head, hidden, bias):
        return F.linear(hidden, head.weight, bias)

    monkeypatch.setattr(LogitsProcessor, "_apply_head", original)
    weight = torch.arange(32, dtype=torch.float32).reshape(8, 4) / 16
    head = SimpleNamespace(weight=weight)
    projector = SimpleNamespace(
        fp8_mtp=False, dummy=torch.zeros(1, 4), calls=[], capacity=24, capacities=[]
    )

    def project(hidden, current_weight, capacity=None):
        capacity = projector.capacity if capacity is None else capacity
        if hidden.shape[0] > capacity:
            raise ValueError(
                "Hidden states exceed the configured vocabulary projection extent"
            )
        projector.calls.append((hidden.clone(), current_weight))
        projector.capacities.append(capacity)
        return F.linear(hidden, current_weight)

    projector.project = project
    controller = impl.DPVocabController(
        projector,
        head,
        head,
        per_request_bound=6,
        dynamic_capacity_supported=True,
    )
    impl._enable_scoped_head_dispatch()
    processor = SimpleNamespace(head_dtype=None)

    def head_call(hidden, bias=None):
        return LogitsProcessor._apply_head(processor, head, hidden, bias)

    sequential = controller.wrap_sequential(lambda hidden: head_call(hidden))
    propose = controller.wrap_propose(lambda hidden, **kwargs: sequential(hidden))
    sample = controller.wrap_sample(head_call)
    return SimpleNamespace(
        controller=controller,
        projector=projector,
        head=head,
        head_call=head_call,
        sample=sample,
        propose=propose,
    )


@pytest.mark.parametrize("rows", [0, 1, 2, 4, 12, 24])
def test_target_and_draft_have_one_projection_each(harness, rows):
    x = torch.ones(rows, 4)
    expected = F.linear(x, harness.head.weight)
    torch.testing.assert_close(harness.sample(x), expected)
    torch.testing.assert_close(harness.propose(x), expected)
    assert len(harness.projector.calls) == 2
    assert not harness.controller.pending_target
    assert impl._active_projection.get() is None


def test_idle_dummy_replaces_the_missing_target_projection(harness):
    for idle in (False, True, True, False):
        x = torch.ones(2, 4)
        if not idle:
            harness.sample(x)
        harness.propose(x, dummy_run=idle)
    assert len(harness.projector.calls) == 8
    assert harness.projector.calls[2][0].shape[0] == 1
    assert not harness.controller.pending_target


def test_unscoped_prompt_logits_keep_the_original_path(harness):
    x = torch.ones(2, 4)
    harness.head_call(x)
    assert not harness.projector.calls


def test_parameter_replacement_is_resolved_at_the_call(harness):
    weight = torch.full_like(harness.head.weight, 3)
    harness.head.weight = weight
    expected = F.linear(torch.ones(1, 4), weight)
    torch.testing.assert_close(harness.sample(torch.ones(1, 4)), expected)
    harness.propose(torch.ones(1, 4))
    assert all(call[1] is weight for call in harness.projector.calls)


@pytest.mark.parametrize("dummy", [False, True])
def test_fixed_capacity_detects_missing_projection_and_recovers(harness, dummy):
    controller = harness.controller
    x = torch.ones(2, 4)
    if not dummy:
        harness.sample(x)
    bypass = controller.wrap_propose(lambda *args, **kwargs: None)
    with pytest.raises(RuntimeError, match="requires target and draft"):
        bypass(x, dummy_run=dummy)
    assert not controller.pending_target
    assert controller._pair_capacity is None
    harness.sample(x)
    harness.propose(x)


def test_fixed_capacity_detects_target_bypass(harness):
    bypass = harness.controller.wrap_sample(lambda: None)
    with pytest.raises(RuntimeError, match="exactly one target"):
        bypass()
    assert not harness.controller.pending_target


def test_real_draft_requires_target_phase(harness):
    with pytest.raises(RuntimeError, match="preceding target"):
        harness.propose(torch.ones(1, 4))


def test_duplicate_target_or_dummy_is_rejected(harness):
    harness.sample(torch.ones(1, 4))
    with pytest.raises(RuntimeError, match="Previous target"):
        harness.sample(torch.ones(1, 4))
    with pytest.raises(RuntimeError, match="duplicate"):
        harness.propose(torch.ones(1, 4), dummy_run=True)


@pytest.mark.parametrize("positional", [False, True])
@pytest.mark.parametrize(
    "dummy,exc,message",
    [(None, TypeError, "host bool"), (True, RuntimeError, "duplicate")],
)
def test_invalid_propose_aborts_fixed_round(harness, positional, dummy, exc, message):
    controller = harness.controller
    x = torch.ones(1, 4)
    sequential = controller.wrap_sequential(harness.head_call)

    @controller.wrap_propose
    def propose(hidden, dp_sync=None, dummy_run=False):
        return sequential(hidden)

    harness.sample(x)
    with pytest.raises(exc, match=message):
        if positional:
            propose(x, None, dummy)
        else:
            propose(x, dummy_run=dummy)
    assert len(harness.projector.calls) == 1
    assert not controller.pending_target
    assert controller._pair_projections is None
    assert impl._active_projection.get() is None
    with pytest.raises(RuntimeError, match="preceding target"):
        propose(x)
    harness.sample(x)
    propose(x)
    assert len(harness.projector.calls) == 3


@pytest.mark.parametrize("dynamic", [False, True])
def test_direct_runner_abort_between_sample_and_propose(harness, dynamic):
    controller = harness.controller
    if dynamic:
        controller.enable_dynamic_capacity()
    sync = SimpleNamespace(num_reqs=2)
    runner = SimpleNamespace(execute_model_state=None)
    x = torch.ones(1, 4)

    def sample_tokens(abort):
        if runner.execute_model_state is None:
            return None
        runner.execute_model_state = None
        harness.sample(x)
        if abort:
            raise RuntimeError("abort before propose")
        return harness.propose(x, dp_sync=sync)

    runner.sample_tokens = sample_tokens
    run = controller.wrap_sample_tokens(runner)
    assert run(False) is None
    runner.execute_model_state = SimpleNamespace(dp_sync=sync)
    with pytest.raises(RuntimeError, match="abort before propose"):
        run(True)
    assert not controller.pending_target
    assert controller._pair_capacity is None and controller._pair_projections is None
    assert impl._active_projection.get() is None
    runner.execute_model_state = SimpleNamespace(dp_sync=sync)
    assert run(False) is not None
    assert harness.projector.capacities == [12 if dynamic else 24] * 3


def test_scope_is_cleared_after_failure(harness):
    with pytest.raises(ValueError), harness.controller.scope():
        raise ValueError("test")
    assert impl._active_projection.get() is None


def test_dispatch_install_is_idempotent(harness):
    original = LogitsProcessor._apply_head
    impl._enable_scoped_head_dispatch()
    assert LogitsProcessor._apply_head is original


def test_projection_scope_rejects_bias_without_changing_default(harness):
    x = torch.ones(1, 4)
    with pytest.raises(ValueError, match="precision or bias"):
        harness.sample(x, torch.ones(8))
    expected = F.linear(x, harness.head.weight, torch.ones(8))
    torch.testing.assert_close(harness.head_call(x, torch.ones(8)), expected)


@pytest.mark.parametrize("maxseq", [1, 2, 3, 5, 9])
@pytest.mark.parametrize("steps", [1, 2, 5, 9])
def test_capacity_uses_only_shared_request_bound_after_warmup(maxseq, steps):
    full = maxseq * (steps + 1)
    controller = impl.DPVocabController(
        SimpleNamespace(fp8_mtp=False, capacity=full),
        None,
        None,
        per_request_bound=steps + 1,
        dynamic_capacity_supported=True,
    )
    for requests in range(1, maxseq + 1):
        assert controller.capacity_for(SimpleNamespace(num_reqs=requests)) == full
    controller.enable_dynamic_capacity()
    for requests in range(1, maxseq + 1):
        assert controller.capacity_for(
            SimpleNamespace(num_reqs=requests)
        ) == requests * (steps + 1)
    for unknown in [
        None,
        SimpleNamespace(),
        *[SimpleNamespace(num_reqs=n) for n in (0, -1, maxseq + 1, True, 1.5)],
    ]:
        assert controller.capacity_for(unknown) == full


def test_unsupported_executor_policy_stays_full_capacity():
    controller = impl.DPVocabController(
        SimpleNamespace(fp8_mtp=False, capacity=18),
        None,
        None,
        per_request_bound=6,
        dynamic_capacity_supported=False,
    )
    controller.enable_dynamic_capacity()
    assert not controller.dynamic_capacity
    assert controller.capacity_for(SimpleNamespace(num_reqs=2)) == 18


@pytest.mark.parametrize("requests", [1, 2, 4, None])
@pytest.mark.parametrize("dummy", [False, True])
def test_one_common_capacity_covers_real_and_dummy_pair(harness, requests, dummy):
    controller = harness.controller
    controller.enable_dynamic_capacity()
    sync = SimpleNamespace(num_reqs=requests) if requests is not None else None
    expected = requests * 6 if requests is not None else harness.projector.capacity
    target, draft = torch.ones(3, 4), torch.ones(2, 4)
    if dummy:
        harness.propose(draft, dp_sync=sync, dummy_run=True)
    else:
        with controller.pair(sync):
            harness.sample(target)
            harness.propose(draft, dp_sync=sync)
    assert harness.projector.capacities == [expected, expected]
    assert not controller.pending_target and controller._pair_capacity is None


def test_positional_propose_arguments_keep_dummy_and_real_agreement(harness):
    controller = harness.controller
    controller.enable_dynamic_capacity()
    sync = SimpleNamespace(num_reqs=2)
    sequential = controller.wrap_sequential(harness.head_call)

    def original(hidden, dp_sync=None, dummy_run=False):
        return sequential(hidden)

    propose = controller.wrap_propose(original)
    x = torch.ones(2, 4)
    propose(x, sync, True)
    with controller.pair(sync):
        harness.sample(x)
        propose(x, sync, False)
    assert harness.projector.capacities == [12, 12, 12, 12]


def test_changed_draft_agreement_raises_without_local_capacity_fallback(harness):
    controller = harness.controller
    controller.enable_dynamic_capacity()
    with (
        pytest.raises(RuntimeError, match="same DP capacity"),
        controller.pair(SimpleNamespace(num_reqs=2)),
    ):
        harness.sample(torch.ones(2, 4))
        harness.propose(torch.ones(2, 4), dp_sync=SimpleNamespace(num_reqs=1))
    assert harness.projector.capacities == [12]
    assert not controller.pending_target and controller._pair_capacity is None


def test_local_overflow_raises_without_changing_collective_extent(harness):
    controller = harness.controller
    controller.enable_dynamic_capacity()
    with (
        pytest.raises(ValueError, match="extent"),
        controller.pair(SimpleNamespace(num_reqs=1)),
    ):
        harness.sample(torch.ones(7, 4))
    assert not harness.projector.capacities
    assert not controller.pending_target and controller._pair_capacity is None


def test_pair_aborted_after_target_clears_state_for_next_rpc(harness):
    controller = harness.controller
    controller.enable_dynamic_capacity()
    sync = SimpleNamespace(num_reqs=2)
    with pytest.raises(RuntimeError, match="abort"), controller.pair(sync):
        harness.sample(torch.ones(2, 4))
        raise RuntimeError("abort before propose")
    assert not controller.pending_target and controller._pair_capacity is None
    with controller.pair(sync):
        harness.sample(torch.ones(2, 4))
        harness.propose(torch.ones(2, 4), dp_sync=sync)
    assert harness.projector.capacities == [12, 12, 12]
    assert impl._active_projection.get() is None


def test_pair_rejects_missing_extra_and_nested_phases(harness):
    controller = harness.controller
    controller.enable_dynamic_capacity()
    sync = SimpleNamespace(num_reqs=2)
    with (
        pytest.raises(RuntimeError, match="requires target and draft"),
        controller.pair(sync),
    ):
        pass
    with (
        pytest.raises(RuntimeError, match="must not overlap"),
        controller.pair(sync),
        controller.pair(sync),
    ):
        pass
    with pytest.raises(RuntimeError, match="extra vocabulary"), controller.pair(sync):
        harness.sample(torch.ones(2, 4))
        harness.propose(torch.ones(2, 4), dp_sync=sync)
        controller.project(torch.ones(2, 4), harness.head.weight)
    assert not controller.pending_target and controller._pair_capacity is None


@pytest.mark.parametrize(
    "group,full,capacity,rank",
    [
        (g, full, c, rank)
        for g, full, c in [(4, 4, 1), (2, 4, 2), (4, 18, 6), (4, 18, 12), (4, 18, 18)]
        for rank in range(g)
    ],
)
@pytest.mark.parametrize("fp8", [False, True])
def test_packed_peer_routing_preserves_owner_and_unused_storage(
    monkeypatch, group, full, capacity, rank, fp8
):
    """Simulate unequal peers against the full-weight oracle, not each other."""
    hidden_size, shard_rows = 4, 3
    weight = (
        torch.arange(group * shard_rows * hidden_size, dtype=torch.float32).reshape(
            group * shard_rows, hidden_size
        )
        / 8
    )
    peers = [
        torch.arange(
            (capacity - rank % (capacity + 1)) * hidden_size, dtype=torch.float32
        ).reshape(-1, hidden_size)
        + rank * 100
        for rank in range(group)
    ]
    peers[0] = torch.empty(0, hidden_size)
    p = impl.DPVocabProjection.__new__(impl.DPVocabProjection)
    p.capacity, p.group_size, p.group_rank = full, group, rank
    p.hidden_size, p.shard_rows, p.vocab_size = (
        hidden_size,
        shard_rows,
        group * shard_rows,
    )
    p.dtype, p.device, p.group = weight.dtype, weight.device, object()
    p.input = torch.full((full, hidden_size), -123.0)
    p.gathered = torch.full((group * full, hidden_size), -123.0)
    p.partial = torch.full((group * full, shard_rows), -123.0)
    p.received = torch.full_like(p.partial, -123.0)
    padded = []
    for peer in peers:
        x = torch.zeros(capacity, hidden_size)
        x[: len(peer)] = peer
        padded.append(x)

    def gather(out, inp, *, group):
        assert group is p.group and inp.shape[0] == capacity
        torch.testing.assert_close(inp, padded[rank], rtol=0, atol=0)
        out.copy_(torch.cat(padded))

    def exchange(out, partial, *, group):
        assert group is p.group and partial.shape[0] == p.group_size * capacity
        torch.testing.assert_close(
            partial,
            F.linear(
                torch.cat(padded), weight[rank * shard_rows : (rank + 1) * shard_rows]
            ),
            rtol=0,
            atol=0,
        )
        out.copy_(
            torch.cat(
                [
                    F.linear(
                        padded[rank], weight[j * shard_rows : (j + 1) * shard_rows]
                    )
                    for j in range(p.group_size)
                ]
            )
        )

    monkeypatch.setattr(impl.dist, "all_gather_into_tensor", gather)
    monkeypatch.setattr(impl.dist, "all_to_all_single", exchange)
    params = {}
    full_weight = weight
    if fp8:
        full_weight = weight.to(torch.float8_e4m3fn)
        scales = torch.arange(1, p.vocab_size + 1, dtype=torch.float32)
        params["weight_scale"] = scales
        weight = full_weight.float() * scales[:, None]

        def fp8_mm(x, w, sx, sw, y, *, backend):
            assert backend == "ixmm"
            y.copy_(F.linear(x, w.float() * sw[:, None]))

        monkeypatch.setattr(
            impl.ixfops, "fp8_per_token_dynamic_scaled", lambda x: (x, None)
        )
        monkeypatch.setattr(impl.ixfops, "fp8_per_channel_mm", fp8_mm)

    result = p.project(peers[rank], full_weight, capacity=capacity, **params)
    expected = F.linear(peers[rank], weight)
    torch.testing.assert_close(result, expected, rtol=0, atol=0)
    for tensor, extent in [
        (p.input, capacity),
        (p.gathered, group * capacity),
        (p.partial, group * capacity),
        (p.received, group * capacity),
    ]:
        assert torch.all(tensor[extent:] == -123)
    # Later draft traffic must not overwrite returned target logits.
    p.received.fill_(987)
    torch.testing.assert_close(result, expected, rtol=0, atol=0)


@pytest.mark.parametrize("dynamic", [True, False])
@pytest.mark.parametrize("steps", [1, 2, 3, 5])
@pytest.mark.parametrize("dummy", [False, True])
@pytest.mark.parametrize("num_reqs", [1, 3, None])
@pytest.mark.parametrize("tp_size", [1, 2])
def test_fp8_mtp_collective_order_and_extent(
    harness, steps, dummy, num_reqs, tp_size, dynamic
):
    draft = SimpleNamespace(
        weight=harness.head.weight.clone(), weight_scale=torch.ones(8)
    )
    calls = []

    def project(hidden, weight, capacity=None, *, weight_scale=None):
        calls.append(
            (weight is draft.weight, weight_scale is draft.weight_scale, capacity)
        )
        return F.linear(hidden, weight)

    def local(head, hidden, bias):
        assert head is draft and bias is None
        calls.append("local")
        return F.linear(hidden, head.weight)

    draft.quant_method = SimpleNamespace(apply=local)
    draft.tp_size = tp_size
    harness.projector.fp8_mtp = True
    harness.projector.project = project
    harness.projector.capacity = 4 * (steps + 1)
    ctrl = impl.DPVocabController(
        harness.projector,
        harness.head,
        draft,
        per_request_bound=steps + 1,
        dynamic_capacity_supported=True,
    )
    if dynamic:
        ctrl.enable_dynamic_capacity()
    sample = ctrl.wrap_sample(harness.head_call)
    processor = SimpleNamespace(head_dtype=None)

    @ctrl.wrap_sequential
    def draft_sample(x):
        return LogitsProcessor._apply_head(processor, draft, x, None)

    @ctrl.wrap_propose
    def propose(x, dp_sync=None, dummy_run=False):
        for _ in range(steps):
            draft_sample(x)

    sync = SimpleNamespace(num_reqs=num_reqs)
    x = torch.ones(1, 4)
    if dummy:
        propose(x, sync, True)
    elif not dynamic:
        sample(x)
        propose(x, sync)
    else:
        with ctrl.pair(sync):
            sample(x)
            propose(x, sync)
    bound = (num_reqs or 4) if dynamic else 4
    expected_draft = "local" if tp_size > 1 else (True, True, bound)
    assert calls == [(False, False, bound * (steps + 1))] + [expected_draft] * steps
    with pytest.raises(RuntimeError, match="Expected target"), ctrl.pair(sync):
        draft_sample(x)


@pytest.mark.parametrize("tp_size", [1, 2])
def test_install_accepts_autoregressive_mtp_subclass(harness, monkeypatch, tp_size):
    from vllm.v1.worker.gpu.spec_decode.mtp.speculator import MTPSpeculator

    draft = MTPSpeculator.__new__(MTPSpeculator)
    wt = torch.zeros(64, 128, dtype=torch.bfloat16)
    proxy = SimpleNamespace(
        weight=wt.to(torch.float8_e4m3fn),
        weight_scale=torch.ones(wt.shape[0]),
        tp_size=tp_size,
    )
    draft.speculative_config = SimpleNamespace(enforce_eager=True)
    draft.model = SimpleNamespace(get_dp_vocab_fp8_head=lambda: proxy)
    draft.num_speculative_steps = 3
    draft.use_local_argmax_reduction = False
    head = SimpleNamespace(
        weight=wt, quant_method=impl.UnquantizedEmbeddingMethod(), tp_size=tp_size
    )
    runner = SimpleNamespace(
        speculator=draft,
        model=SimpleNamespace(
            lm_head=head, logits_processor=SimpleNamespace(head_dtype=None)
        ),
        scheduler_config=SimpleNamespace(max_num_seqs=6),
        parallel_config=SimpleNamespace(distributed_executor_backend="mp"),
        model_state=SimpleNamespace(num_new_sampled_tokens_per_step=1),
        sample=lambda: None,
        sample_tokens=lambda: None,
        execute_model_state=None,
    )
    group = SimpleNamespace(world_size=1, ranks=[0, 1])
    for func in ("get_pp_group", "get_tp_group", "get_dp_group"):
        monkeypatch.setattr(impl, func, lambda: group)
    monkeypatch.setattr(
        impl, "get_tp_group", lambda: SimpleNamespace(world_size=tp_size)
    )
    monkeypatch.setattr(impl.torch.cuda, "synchronize", lambda: None)

    def make_projector(weight, capacity, ranks, group_size, *, fp8_mtp):
        assert fp8_mtp and group_size == 2
        return SimpleNamespace(
            capacity=capacity,
            fp8_mtp=fp8_mtp,
            dtype=weight.dtype,
            shard_rows=32,
            dummy=weight[:1],
            project=lambda *args: None,
        )

    monkeypatch.setattr(impl, "DPVocabProjection", make_projector)
    for width in (32, 96):
        with monkeypatch.context() as invalid:
            invalid.setattr(head, "weight", wt[:, :width].contiguous())
            invalid.setattr(proxy, "weight", head.weight.to(torch.float8_e4m3fn))
            with pytest.raises(ValueError, match="aligned shards"):
                impl.install_dp_vocab_projection(runner, 2)
    with monkeypatch.context() as invalid:
        invalid.delattr(proxy, "weight_scale")
        with pytest.raises(ValueError, match="aligned shards"):
            impl.install_dp_vocab_projection(runner, 2)
    with monkeypatch.context() as invalid:
        invalid.setattr(proxy, "weight_scale", proxy.weight_scale[:-1])
        with pytest.raises(ValueError, match="aligned shards"):
            impl.install_dp_vocab_projection(runner, 2)
    if tp_size > 1:
        proxy.tp_size = 1
        with pytest.raises(ValueError, match="aligned shards"):
            impl.install_dp_vocab_projection(runner, 2)
        proxy.tp_size = tp_size
    controller = impl.install_dp_vocab_projection(runner, 2)
    assert runner.sample_tokens() is None
    runner.execute_model_state = SimpleNamespace(dp_sync=None)
    with pytest.raises(RuntimeError, match="requires target and draft"):
        runner.sample_tokens()
    assert controller.expected_projections == 4
    assert controller.heads[1] is proxy


def test_target_only_autoregressive_all_busy_and_idle_ranks(monkeypatch):
    """Target-only AutoRegressiveSpeculator aligns active and idle ranks."""

    def original(processor, head, hidden, bias):
        return F.linear(hidden, head.weight, bias)

    monkeypatch.setattr(LogitsProcessor, "_apply_head", original)
    weight = torch.arange(32, dtype=torch.float32).reshape(8, 4) / 16
    head = SimpleNamespace(weight=weight)
    processor = SimpleNamespace(head_dtype=None)
    dp_sync = SimpleNamespace(num_reqs=2)

    def make_rank():
        projector = SimpleNamespace(
            fp8_mtp=False, dummy=torch.zeros(1, 4), calls=[], capacity=24, capacities=[]
        )

        def project(hidden, current_weight, capacity=None):
            cap = projector.capacity if capacity is None else capacity
            projector.calls.append((hidden.clone(), current_weight))
            projector.capacities.append(cap)
            return F.linear(hidden, current_weight)

        projector.project = project
        controller = impl.DPVocabController(
            projector,
            head,
            None,
            per_request_bound=4,
            dynamic_capacity_supported=True,
        )
        controller.enable_dynamic_capacity()
        impl._enable_scoped_head_dispatch()

        def head_call(hidden, bias=None):
            return LogitsProcessor._apply_head(processor, head, hidden, bias)

        sample = controller.wrap_sample(head_call)
        propose = controller.wrap_propose(lambda hidden, **kwargs: hidden)
        return SimpleNamespace(
            controller=controller,
            projector=projector,
            sample=sample,
            propose=propose,
        )

    # All-busy step across two ranks
    r0, r1 = make_rank(), make_rank()
    x0 = torch.ones(3, 4)
    x1 = torch.ones(2, 4) * 2
    for rank, x in ((r0, x0), (r1, x1)):
        with rank.controller.pair(dp_sync):
            out = rank.sample(x)
            torch.testing.assert_close(out, F.linear(x, weight))
            rank.propose(x, dp_sync=dp_sync, dummy_run=False)
    assert len(r0.projector.calls) == 1
    assert len(r1.projector.calls) == 1
    assert r0.projector.capacities == [8]
    assert r1.projector.capacities == [8]

    # Active + idle mixed step: rank 0 active, rank 1 idle dummy_run=True
    with r0.controller.pair(dp_sync):
        out0 = r0.sample(x0)
        torch.testing.assert_close(out0, F.linear(x0, weight))
        r0.propose(x0, dp_sync=dp_sync, dummy_run=False)
    r1.propose(x1, dp_sync=dp_sync, dummy_run=True)
    assert len(r0.projector.calls) == 2
    assert len(r1.projector.calls) == 2
    assert r0.projector.capacities == [8, 8]
    assert r1.projector.capacities == [8, 8]
    assert not r0.controller.pending_target
    assert not r1.controller.pending_target


@pytest.mark.parametrize("head_kind", ["original", "w8a8", "w4a8", "outer_wrapper"])
def test_install_dp_vocab_projection_uses_public_active_lm_head(monkeypatch, head_kind):
    """DP vocab projection checks public active_lm_head for original/W8A8/W4A8."""
    from vllm.model_executor.layers.vocab_parallel_embedding import (
        UnquantizedEmbeddingMethod,
    )
    from vllm.v1.worker.gpu.spec_decode.mtp.speculator import MTPSpeculator

    from vllm_iluvatar.models.glm_moe_dsa.fp8_model import (
        IluGlmMoeDsaFp8ForCausalLM,
    )
    from vllm_iluvatar.models.glm_moe_dsa.fp8_mtp import (
        IluGlmMoeDsaFp8MTP,
    )
    from vllm_iluvatar.models.glm_moe_dsa.perf.projections import (
        W4A8HeadProxy,
        W8A8HeadProxy,
    )

    class _FakeProjection:
        def __init__(self, weight, capacity, ranks, group_size, *, fp8_mtp=False):
            self.capacity = capacity
            self.fp8_mtp = fp8_mtp
            self.dtype = weight.dtype
            self.shard_rows = weight.shape[0] // group_size
            self.dummy = torch.zeros(1, weight.shape[1], dtype=weight.dtype)

        def project(self, hidden, weight, capacity=None):
            return hidden

    monkeypatch.setattr(impl, "get_tp_group", lambda: SimpleNamespace(world_size=1))
    monkeypatch.setattr(impl, "get_pp_group", lambda: SimpleNamespace(world_size=1))
    monkeypatch.setattr(impl, "get_dp_group", lambda: SimpleNamespace(ranks=[0, 1]))
    monkeypatch.setattr(impl, "DPVocabProjection", _FakeProjection)
    monkeypatch.setattr(impl.torch.cuda, "synchronize", lambda: None)

    base_head = SimpleNamespace(
        weight=torch.zeros((8, 4), dtype=torch.bfloat16),
        quant_method=UnquantizedEmbeddingMethod(),
    )
    glm_model = IluGlmMoeDsaFp8ForCausalLM.__new__(IluGlmMoeDsaFp8ForCausalLM)
    torch.nn.Module.__init__(glm_model)
    glm_model.lm_head = base_head
    glm_model.logits_processor = SimpleNamespace(head_dtype=None)
    glm_model._lm_head_proxy = None

    if head_kind == "w8a8":
        glm_model._lm_head_proxy = W8A8HeadProxy.__new__(W8A8HeadProxy)
        assert glm_model.active_lm_head is glm_model._lm_head_proxy
        target_model = glm_model
    elif head_kind == "w4a8":
        glm_model._lm_head_proxy = W4A8HeadProxy.__new__(W4A8HeadProxy)
        assert glm_model.active_lm_head is glm_model._lm_head_proxy
        target_model = glm_model
    elif head_kind == "outer_wrapper":
        target_model = SimpleNamespace(
            language_model=glm_model,
            active_lm_head=SimpleNamespace(weight=torch.zeros((8, 4))),
        )
    else:
        assert glm_model.active_lm_head is base_head
        target_model = glm_model

    # Verify W4A8 draft proxy is never returned as an FP8 DP vocab draft head.
    draft_mtp = IluGlmMoeDsaFp8MTP.__new__(IluGlmMoeDsaFp8MTP)
    torch.nn.Module.__init__(draft_mtp)
    draft_mtp.model = SimpleNamespace(
        num_mtp_layers=1,
        mtp_start_layer_idx=1,
        layers={
            "1": SimpleNamespace(_fp8_head_proxy=W4A8HeadProxy.__new__(W4A8HeadProxy))
        },
        logits_processor=SimpleNamespace(head_dtype=None),
    )
    assert draft_mtp.get_dp_vocab_fp8_head() is None

    draft = MTPSpeculator.__new__(MTPSpeculator)
    draft.num_speculative_steps = 3
    draft.speculative_config = SimpleNamespace(enforce_eager=False)
    draft.model = draft_mtp
    draft.propose = lambda *args, **kwargs: None

    runner = SimpleNamespace(
        model=target_model,
        speculator=draft,
        scheduler_config=SimpleNamespace(max_num_seqs=4),
        parallel_config=SimpleNamespace(distributed_executor_backend="mp"),
        model_state=SimpleNamespace(num_new_sampled_tokens_per_step=1),
        sample=lambda *args, **kwargs: None,
        sample_tokens=lambda *args, **kwargs: None,
        execute_model_state=None,
    )
    if head_kind == "original":
        controller = impl.install_dp_vocab_projection(runner, group_size=2)
        assert controller.heads == (base_head,)
        assert controller.expected_projections == 1
    else:
        with pytest.raises(ValueError, match="incompatible with quantized or proxied"):
            impl.install_dp_vocab_projection(runner, group_size=2)
