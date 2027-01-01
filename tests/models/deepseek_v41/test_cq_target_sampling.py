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


@pytest.mark.usefixtures("require_dsv41_kernels")
@pytest.mark.parametrize("steps,enabled", [(3, True), (5, True), (5, False)])
def test_target_vocab_priority(monkeypatch, default_vllm_config, steps, enabled):
    from vllm import envs
    from vllm.model_executor.layers.logits_processor import LogitsProcessor
    from vllm.model_executor.layers.vocab_parallel_embedding import (
        ParallelLMHead,
        UnquantizedEmbeddingMethod,
    )

    from vllm_iluvatar.models.deepseek_v41 import target_vocab
    from vllm_iluvatar.models.deepseek_v41.perf.ivcore30 import target_greedy

    monkeypatch.setitem(vars(envs), "VLLM_ILU_V41_TARGET_VOCAB_GREEDY", enabled)
    monkeypatch.setitem(vars(envs), "VLLM_ILU_DP_VOCAB_GROUP_SIZE", 0)
    group = Mock(world_size=8, rank_in_group=0)
    monkeypatch.setattr(target_vocab, "get_dp_group", lambda: group)
    cq = Mock(return_value="cq")
    monkeypatch.setattr(target_greedy, "try_sample_target_greedy", cq)

    runner = make_runner()
    runner.vllm_config = default_vllm_config
    runner.vllm_config.parallel_config.data_parallel_size = 8
    runner.speculator = None
    runner.rejection_sampler.num_speculative_steps = steps
    runner.gather_batch_req_state = Mock()
    runner.execute_model = target_vocab.active_step.get
    head = ParallelLMHead.__new__(ParallelLMHead)
    torch.nn.Module.__init__(head)
    head.quant_method = UnquantizedEmbeddingMethod()
    head.weight = torch.empty((128, 8), dtype=torch.bfloat16)
    runner.model.lm_head = head
    runner.model.logits_processor = LogitsProcessor(128)

    CQModelState.__new__(CQModelState).configure_prefix_reuse(runner)
    width = steps + 1
    batch = SimpleNamespace(num_reqs=1, logits_indices=torch.arange(width))
    shard = runner.execute_model()
    if enabled:
        shard.capacity_now = width  # Unanimous DP vote for this step only.
        shard.sample = Mock(return_value="sharded")
        assert runner.sample(None, batch, None) == "sharded"
        shard.sample.assert_called_once_with(runner, None, batch, width)
        cq.assert_not_called()
    else:
        assert shard is None

    assert runner.sample(None, batch, None) == "cq"
    cq.assert_called_once_with(runner, None, batch, None)


@pytest.mark.parametrize("idle", [False, True])
def test_target_vocab_execute_clears_capacity(monkeypatch, default_vllm_config, idle):
    from vllm.model_executor.layers.logits_processor import LogitsProcessor
    from vllm.model_executor.layers.vocab_parallel_embedding import (
        ParallelLMHead,
        UnquantizedEmbeddingMethod,
    )

    from vllm_iluvatar.models.deepseek_v41 import target_vocab
    from vllm_iluvatar.v1.worker.idle_dummy_state import idle_dummy_batch_scope

    group = Mock(world_size=8, rank_in_group=0)
    group.device_communicator.all_gather_into_tensor = Mock()
    monkeypatch.setattr(target_vocab, "get_dp_group", lambda: group)

    head = ParallelLMHead.__new__(ParallelLMHead)
    torch.nn.Module.__init__(head)
    head.quant_method = UnquantizedEmbeddingMethod()
    head.weight = torch.empty((128, 8), dtype=torch.bfloat16)

    state_holder = []
    batch_obj = SimpleNamespace(
        num_reqs=1,
        has_prefill=False,
        logits_indices=torch.arange(4, dtype=torch.int32),
    )

    def execute():
        st = target_vocab.active_step.get()
        state_holder.append(st)
        st.capacity_now = 4
        if idle:
            st.project = Mock()
            return "idle"
        raise RuntimeError("boom")

    runner = make_runner()
    runner.vllm_config = default_vllm_config
    runner.vllm_config.parallel_config.data_parallel_size = 8
    runner.vllm_config.scheduler_config.max_num_seqs = 8
    runner.speculator = None
    runner.rejection_sampler.num_speculative_steps = 3
    runner.model.lm_head = head
    runner.model.logits_processor = LogitsProcessor(128)
    runner.gather_batch_req_state = lambda scheduler_output, dummy_run: (None, 4)
    runner.execute_model = execute
    target_vocab.install_target_vocab(runner)

    if idle:
        with idle_dummy_batch_scope():
            assert runner.execute_model() == "idle"
        state_holder[-1].project.assert_called_once_with(4, use_dspark=False)
    else:
        with pytest.raises(RuntimeError, match="boom"):
            runner.execute_model()
    assert target_vocab.active_step.get() is None
    assert state_holder[-1].capacity_now == 0
    assert runner.sample(None, batch_obj, None) == "original"


def test_install_target_vocab_skips_when_merge_dp_sync_disabled(
    monkeypatch, default_vllm_config
):
    from vllm import envs

    from vllm_iluvatar.models.deepseek_v41 import target_vocab

    monkeypatch.setenv("VLLM_ILU_MERGE_DP_SYNC", "0")
    monkeypatch.delitem(vars(envs), "VLLM_ILU_MERGE_DP_SYNC", raising=False)
    ctor = Mock(side_effect=AssertionError("TargetVocab should not be constructed"))
    monkeypatch.setattr(target_vocab, "TargetVocab", ctor)
    runner = make_runner()
    runner.vllm_config = default_vllm_config
    runner.vllm_config.parallel_config.data_parallel_size = 8
    target_vocab.install_target_vocab(runner)
    ctor.assert_not_called()


def test_target_vocab_syncs_dspark_fallback_across_ranks(
    monkeypatch, default_vllm_config
):
    from vllm_iluvatar.models.deepseek_v41 import target_vocab

    class _FakePG:
        pass

    monkeypatch.setattr(target_vocab.TargetVocab, "_init_dspark", lambda self: object())
    monkeypatch.setattr(target_vocab.dist, "ProcessGroup", _FakePG)
    monkeypatch.setattr(target_vocab.dist, "is_initialized", lambda: True)
    monkeypatch.setattr(
        target_vocab.dist,
        "all_reduce",
        lambda t, op=None, group=None: t.zero_(),
    )
    group = SimpleNamespace(
        world_size=8,
        rank_in_group=1,
        cpu_group=_FakePG(),
        device_communicator=SimpleNamespace(all_gather_into_tensor=Mock()),
    )
    runner = SimpleNamespace(
        vllm_config=default_vllm_config,
        rejection_sampler=SimpleNamespace(num_speculative_steps=3),
    )
    tv = target_vocab.TargetVocab(
        runner, torch.empty((128, 8), dtype=torch.bfloat16), group
    )
    assert tv._dspark is None
    assert tv.fused_limit == 0
    assert tv.partial is None


def test_target_vocab_sync_vote_and_resolve_capacity():
    from vllm_iluvatar.models.deepseek_v41.target_vocab import TargetVocab

    tv = TargetVocab.__new__(TargetVocab)
    tv.vote = 6
    tv.fused_limit = 64
    assert tv.sync_vote(idle=False) == 6
    assert tv.sync_vote(idle=True) == -1
    tv.fused_limit = 0
    assert tv.sync_vote(idle=True) == 0

    cases = [
        (64, None, 0),
        (64, [-1, -1], 0),
        (64, [4, -1, -1, -1, -1, -1, -1, -1], 4),
        (64, [6, 12], 12),
        (64, [0, 12], 0),
        (64, [60, 66], 0),
        (64, [4, 68, 4, 4, 4, 4, 4, 4], 0),
        (64, [68, 72], 72),
        (0, [4, 68, 4, 4, 4, 4, 4, 4], 68),
    ]
    for limit, votes, expected in cases:
        tv.fused_limit = limit
        tv.vote = 6
        tv.capacity_now = 24
        tv.resolve_capacity(
            None if votes is None else torch.tensor(votes, dtype=torch.int32)
        )
        assert tv.capacity_now == expected and tv.vote == 0


@pytest.mark.usefixtures("require_dsv41_kernels")
@pytest.mark.parametrize("cap,dp_size", [(24, 8), (12, 16)])
def test_idle_vocab_shard_keeps_fp32_winner(default_vllm_config, cap, dp_size):
    from vllm_iluvatar.models.deepseek_v41.target_vocab import TargetVocab

    def gather(dst, src):
        if src.ndim == 2:
            assert not src.count_nonzero().item()
            dst.zero_()
            dst[-1, :2] = 1

    group = SimpleNamespace(
        world_size=dp_size,
        rank_in_group=0,
        device_communicator=SimpleNamespace(all_gather_into_tensor=gather),
    )
    runner = SimpleNamespace(
        vllm_config=default_vllm_config,
        rejection_sampler=SimpleNamespace(num_speculative_steps=5),
    )
    runner.vllm_config.scheduler_config.max_num_seqs = cap // 6
    weight = torch.zeros((256 * dp_size, 5120), dtype=torch.bfloat16, device="cuda")
    weight[0, 0] = weight[255, 0] = 1
    weight[255, 1] = 2**-9  # 1 + 2^-9 and 1 tie after BF16 rounding.
    tv = TargetVocab(runner, weight, group)
    tv.send.fill_(1)
    _, rows = tv.project(cap, use_dspark=True)
    assert (~tv.keys[rows - 1].item() & 0xFFFFFFFF) == 255


@pytest.mark.usefixtures("require_dsv41_kernels")
@pytest.mark.parametrize(
    "cap,dp_size,shard_cols",
    [(4, 8, 16160), (16, 8, 16160), (68, 8, 16160), (68, 2, 32784)],
)
def test_target_vocab_cq_dspark_matches_triton(
    default_vllm_config, cap, dp_size, shard_cols
):
    import ixformer.inference.functions as ixfops

    from vllm_iluvatar.models.deepseek_v41.target_vocab import TargetVocab

    device = torch.device("cuda", torch.cuda.current_device())
    gen = torch.Generator(device=device).manual_seed(20261219 + cap + shard_cols)
    width = 4
    vocab = shard_cols * dp_size
    hidden_dim = 5120

    # Local 1-GPU simulation of all DP ranks with distinct rows & non-identity indices.
    weight = (
        torch.randn(
            (vocab, hidden_dim), dtype=torch.bfloat16, device=device, generator=gen
        )
        * 0.05
    )
    num_reqs = cap // width
    pool_len = cap + 5
    logits_indices = torch.randperm(pool_len, device=device, generator=gen)[:cap].to(
        torch.int32
    )
    cu_num_logits = torch.arange(0, cap + 1, width, dtype=torch.int32, device=device)
    hidden_pools = [
        torch.randn(
            (pool_len, hidden_dim), dtype=torch.bfloat16, device=device, generator=gen
        )
        for _ in range(dp_size)
    ]
    gathered = torch.cat(
        [pool.index_select(0, logits_indices) for pool in hidden_pools], dim=0
    )

    positions = torch.arange(10, 10 + pool_len, dtype=torch.int64, device=device)
    idx_mapping = torch.arange(num_reqs, dtype=torch.int32, device=device)
    seq_lens = torch.full((num_reqs,), 32, dtype=torch.int32, device=device)
    prefill_len = torch.full((num_reqs,), 4, dtype=torch.int32, device=device)
    batch = SimpleNamespace(
        num_reqs=num_reqs,
        has_prefill=False,
        cu_num_logits=cu_num_logits,
        input_ids=torch.full((pool_len,), 17, dtype=torch.int32, device=device),
        positions=positions,
        logits_indices=logits_indices,
        idx_mapping=idx_mapping,
        seq_lens=seq_lens,
    )

    dspark_key_buf = torch.empty(
        (dp_size * cap * dp_size,), dtype=torch.int64, device=device
    )
    triton_key_buf = torch.empty_like(dspark_key_buf)
    key_dtypes_seen: dict[bool, set[torch.dtype]] = {True: set(), False: set()}

    class _SimComm:
        def __init__(self, rank_box, key_buf, mode_flag):
            self._rank_box = rank_box
            self._key_buf = key_buf
            self._mode_flag = mode_flag

        def all_gather_into_tensor(self, dst, src):
            r = self._rank_box[0]
            if src.ndim == 2:
                torch.testing.assert_close(
                    src, gathered[r * cap : (r + 1) * cap], rtol=0, atol=0
                )
                dst.copy_(gathered)
                return
            key_dtypes_seen[self._mode_flag].add(src.dtype)
            assert dst.dtype == src.dtype == torch.int32
            chunk = src.numel()
            self._key_buf.view(torch.int32)[r * chunk : (r + 1) * chunk].copy_(src)
            dst.copy_(self._key_buf.view(torch.int32))

    rank_box = [0]
    runner = SimpleNamespace(
        vllm_config=default_vllm_config,
        rejection_sampler=SimpleNamespace(num_speculative_steps=width - 1),
        req_states=SimpleNamespace(prefill_len=SimpleNamespace(gpu=prefill_len)),
    )
    runner.vllm_config.scheduler_config.max_num_seqs = max(32, num_reqs)
    group = SimpleNamespace(
        world_size=dp_size,
        rank_in_group=0,
        device_communicator=_SimComm(rank_box, dspark_key_buf, True),
    )
    tv = TargetVocab(runner, weight, group, max_fused_tokens=256)
    assert tv.can_use_dspark(cap, cap * dp_size)
    expected_fused_limit = min(tv.capacity, 256 if shard_cols <= 32768 else 64)
    assert tv.fused_limit == expected_fused_limit
    use_fused_fp32 = cap <= tv.fused_limit

    for r in range(dp_size):
        rank_box[0] = r
        tv.rank = r
        tv.comm = _SimComm(rank_box, dspark_key_buf, True)
        _, total_rows = tv.project(cap, hidden_pools[r], batch, use_dspark=True)
        if not use_fused_fp32:
            tv.comm = _SimComm(rank_box, triton_key_buf, False)
            tv.project(cap, hidden_pools[r], batch, use_dspark=False)

    assert key_dtypes_seen[True] == {torch.int32}
    if not use_fused_fp32:
        assert key_dtypes_seen[False] == {torch.int32}
    for verify_rank in (0, dp_size - 1):
        rank_hidden = gathered[verify_rank * cap : (verify_rank + 1) * cap]
        exact_argmax = (
            (
                torch.matmul(rank_hidden.float(), weight.float().t())
                if use_fused_fp32
                else ixfops.linear(rank_hidden, weight)
            )
            .argmax(dim=-1)
            .to(torch.int32)
        )
        input_ids = torch.full((pool_len,), 17, dtype=torch.int32, device=device)
        for req in range(num_reqs):
            accept_n = req % width
            base = req * width
            for step in range(accept_n):
                input_ids[int(logits_indices[base + step + 1].item())] = exact_argmax[
                    base + step
                ]
            if accept_n < width - 1:
                input_ids[int(logits_indices[base + accept_n + 1].item())] = (
                    exact_argmax[base + accept_n] + 1
                ) % vocab
        batch.input_ids = input_ids
        tv.rank = verify_rank
        out_d, s_d, rej_d = tv.verify(
            runner, batch, dspark_key_buf, cap, total_rows, use_dspark=True
        )
        if use_fused_fp32:
            # Fused dspark computes exact FP32 argmax; verify against exact FP32 reference.
            expected_tokens = torch.full(
                (num_reqs, width), -1, dtype=torch.int64, device=device
            )
            expected_s = torch.empty((num_reqs,), dtype=torch.int32, device=device)
            expected_rej = torch.empty((num_reqs,), dtype=torch.int32, device=device)
            for req in range(num_reqs):
                accept_n = req % width
                count = accept_n + 1
                expected_tokens[req, :count] = exact_argmax[
                    req * width : req * width + count
                ].to(torch.int64)
                expected_s[req] = count
                expected_rej[req] = width - count
            torch.testing.assert_close(
                out_d.sampled_token_ids, expected_tokens, rtol=0, atol=0
            )
            torch.testing.assert_close(s_d, expected_s, rtol=0, atol=0)
            torch.testing.assert_close(rej_d, expected_rej, rtol=0, atol=0)
        else:
            out_t, s_t, rej_t = tv.verify(
                runner, batch, triton_key_buf, cap, total_rows, use_dspark=False
            )
            torch.testing.assert_close(
                out_d.sampled_token_ids, out_t.sampled_token_ids, rtol=0, atol=0
            )
            torch.testing.assert_close(s_d, s_t, rtol=0, atol=0)
            torch.testing.assert_close(rej_d, rej_t, rtol=0, atol=0)
        if num_reqs >= 4:
            assert s_d.tolist()[:4] == [1, 2, 3, 4]
            assert rej_d.tolist()[:4] == [3, 2, 1, 0]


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


@pytest.mark.parametrize(
    ("perf_enabled", "dp_size", "sub_switches", "expect_relay"),
    [
        (False, 8, False, False),
        (False, 8, True, False),
        (True, 16, True, False),
        (True, 8, False, True),
    ],
)
def test_target_vocab_relay_scoping_and_active_idle_gathers(
    monkeypatch,
    default_vllm_config,
    perf_enabled,
    dp_size,
    sub_switches,
    expect_relay,
):
    import sys

    from vllm import envs
    from vllm.model_executor.layers.logits_processor import LogitsProcessor
    from vllm.model_executor.layers.vocab_parallel_embedding import (
        ParallelLMHead,
        UnquantizedEmbeddingMethod,
    )

    from vllm_iluvatar.models.deepseek_v41 import target_vocab
    from vllm_iluvatar.v1.worker.idle_dummy_state import idle_dummy_batch_scope

    # Base TargetVocab must not import or own CQ ep_p2p relay wiring.
    assert not hasattr(target_vocab, "ep_p2p")

    monkeypatch.setitem(vars(envs), "VLLM_ILU_V41_TARGET_VOCAB_GREEDY", True)
    monkeypatch.setitem(vars(envs), "VLLM_ILU_DP_VOCAB_GROUP_SIZE", 0)
    monkeypatch.setitem(vars(envs), "VLLM_ILU_DSV41_PERF", perf_enabled)
    if sub_switches:
        monkeypatch.setenv("VLLM_ILU_DSV41_EP_P2P", "1")
        monkeypatch.setenv("VLLM_ILU_DSV41_EP8_RELAY_PROFILE", "vote6")
    else:
        monkeypatch.delenv("VLLM_ILU_DSV41_EP_P2P", raising=False)
        monkeypatch.delenv("VLLM_ILU_DSV41_EP8_RELAY_PROFILE", raising=False)

    comm_calls = []

    def fallback_gather(dst, src):
        comm_calls.append((tuple(dst.shape), tuple(src.shape), dst.dtype))
        dst.zero_()

    group = SimpleNamespace(
        world_size=dp_size,
        rank_in_group=0,
        cpu_group=None,
        device_communicator=SimpleNamespace(all_gather_into_tensor=fallback_gather),
    )
    monkeypatch.setattr(target_vocab, "get_dp_group", lambda: group)

    ep_p2p_mod_name = "vllm_iluvatar.models.deepseek_v41.perf.ivcore30.ep_p2p"
    dspark_mod_name = "vllm_iluvatar.models.deepseek_v41.perf.ivcore30.dspark"
    layer_mod_name = "vllm_iluvatar.models.deepseek_v41.perf.ivcore30.layer"
    target_greedy_mod_name = (
        "vllm_iluvatar.models.deepseek_v41.perf.ivcore30.target_greedy"
    )
    from vllm_iluvatar.models.deepseek_v41.perf import ivcore30 as perf_pkg

    # Isolate optional dsv41_kernels-dependent modules so this CPU test works without the package.
    class _DummyDraft:
        pass

    class _DummyTargetGreedyState:
        def reserve_dense(self, *args, **kwargs):
            return 0

    fake_dspark = SimpleNamespace(
        CQDraftModel=_DummyDraft,
        install_draft_sampling=Mock(),
    )
    fake_layer = SimpleNamespace(prepare_cq_layer_weights=Mock())
    fake_target_greedy = SimpleNamespace(
        _FUSED_MAX_TOKENS=0,
        _TargetGreedyState=_DummyTargetGreedyState,
        try_sample_target_greedy=lambda *args, **kwargs: None,
    )
    monkeypatch.setitem(sys.modules, dspark_mod_name, fake_dspark)
    monkeypatch.setitem(sys.modules, layer_mod_name, fake_layer)
    monkeypatch.setitem(sys.modules, target_greedy_mod_name, fake_target_greedy)
    monkeypatch.setattr(perf_pkg, "dspark", fake_dspark, raising=False)
    monkeypatch.setattr(perf_pkg, "layer", fake_layer, raising=False)
    monkeypatch.setattr(perf_pkg, "target_greedy", fake_target_greedy, raising=False)

    relay_calls = []
    relay_accept = [True]

    if expect_relay:
        fake_ep_p2p = SimpleNamespace(
            load_ep_p2p_ops=lambda ws, cfg=None: object(),
            _relay_profile=lambda ws: "vote6",
            try_relay_allgather=lambda g, src, dst: (
                relay_calls.append((tuple(dst.shape), tuple(src.shape), dst.dtype))
                or (dst.zero_() is not None and relay_accept[0])
            ),
        )
        monkeypatch.setitem(sys.modules, ep_p2p_mod_name, fake_ep_p2p)
        monkeypatch.setattr(perf_pkg, "ep_p2p", fake_ep_p2p, raising=False)
    else:
        # Must not even touch ep_p2p when PERF is off or DP != 8.
        poison = SimpleNamespace(
            load_ep_p2p_ops=Mock(
                side_effect=AssertionError("ep_p2p must not be called")
            ),
            _relay_profile=Mock(
                side_effect=AssertionError("ep_p2p must not be called")
            ),
            try_relay_allgather=Mock(
                side_effect=AssertionError("ep_p2p must not be called")
            ),
        )
        monkeypatch.setitem(sys.modules, ep_p2p_mod_name, poison)
        monkeypatch.setattr(perf_pkg, "ep_p2p", poison, raising=False)

    runner = make_runner()
    runner.vllm_config = default_vllm_config
    runner.vllm_config.parallel_config.data_parallel_size = dp_size
    runner.vllm_config.scheduler_config.max_num_seqs = 4
    runner.speculator = None
    runner.rejection_sampler.num_speculative_steps = 3
    runner.gather_batch_req_state = Mock()
    captured = []

    def fake_execute():
        st = target_vocab.active_step.get()
        captured.append(st)
        return "executed"

    runner.execute_model = fake_execute
    head = ParallelLMHead.__new__(ParallelLMHead)
    torch.nn.Module.__init__(head)
    head.quant_method = UnquantizedEmbeddingMethod()
    head.weight = torch.zeros((16 * dp_size, 8), dtype=torch.bfloat16)
    runner.model.lm_head = head
    runner.model.logits_processor = LogitsProcessor(16 * dp_size)

    CQModelState.__new__(CQModelState).configure_prefix_reuse(runner)
    runner.execute_model()
    state = captured[-1]
    assert state is not None
    if not expect_relay:
        assert state._all_gather_into is None
        return

    assert state._all_gather_into is not None
    # Stub linear + Triton kernel so CPU test exercises both hidden and key gathers cleanly.
    monkeypatch.setattr(
        target_vocab.ixfops,
        "linear",
        lambda x, w, output=None: output.zero_() if output is not None else x,
    )
    monkeypatch.setattr(target_vocab, "_greedy_key", {(32,): lambda *a, **kw: None})

    # 1. Active rank: project(cap=4, hidden, batch) issues hidden gather + int32 key gather via relay.
    batch = SimpleNamespace(logits_indices=torch.arange(4, dtype=torch.int64))
    hidden = torch.zeros((4, 8), dtype=torch.bfloat16)
    state.project(4, hidden, batch, use_dspark=False)
    assert len(relay_calls) == 2 and not comm_calls
    assert relay_calls[0] == ((32, 8), (4, 8), torch.bfloat16)
    assert relay_calls[1] == ((512,), (64,), torch.int32)

    # 2. Idle rank via execute_model + idle_dummy_batch_scope: issues both gathers via relay too.
    relay_calls.clear()

    def idle_execute():
        st = target_vocab.active_step.get()
        st.capacity_now = 4
        return "idle"

    orig_wrapped_exec = runner.execute_model
    # Re-install with idle_execute underneath so execute_step drives the idle branch.
    runner2 = make_runner()
    runner2.vllm_config = default_vllm_config
    runner2.vllm_config.parallel_config.data_parallel_size = 8
    runner2.vllm_config.scheduler_config.max_num_seqs = 4
    runner2.speculator = None
    runner2.rejection_sampler.num_speculative_steps = 3
    runner2.gather_batch_req_state = Mock()
    runner2.execute_model = idle_execute
    runner2.model.lm_head = head
    runner2.model.logits_processor = LogitsProcessor(16 * 8)
    CQModelState.__new__(CQModelState).configure_prefix_reuse(runner2)
    with idle_dummy_batch_scope():
        assert runner2.execute_model() == "idle"
    assert len(relay_calls) == 2 and not comm_calls
    assert relay_calls[0] == ((32, 8), (4, 8), torch.bfloat16)
    assert relay_calls[1] == ((512,), (64,), torch.int32)

    # 3. When try_relay_allgather returns False, cleanly falls back to comm.all_gather_into_tensor.
    relay_calls.clear()
    relay_accept[0] = False
    state.project(4, hidden, batch, use_dspark=False)
    assert len(relay_calls) == 2 and len(comm_calls) == 2
    assert comm_calls[0] == ((32, 8), (4, 8), torch.bfloat16)
    assert comm_calls[1] == ((512,), (64,), torch.int32)
    del orig_wrapped_exec


def test_target_vocab_perf_isolation_equal_and_unbalanced_dp(
    default_vllm_config, monkeypatch
):
    """Verify PERF=0 + TARGET_VOCAB_GREEDY=1 keeps fused_limit=64 on equal & unbalanced DP."""
    from vllm import envs
    from vllm.model_executor.layers.logits_processor import LogitsProcessor
    from vllm.model_executor.layers.vocab_parallel_embedding import (
        ParallelLMHead,
        UnquantizedEmbeddingMethod,
    )

    from vllm_iluvatar import envs as ilu_envs
    from vllm_iluvatar.models.deepseek_v41 import target_vocab
    from vllm_iluvatar.models.deepseek_v41.model_state import IluDeepseekV41ModelState
    from vllm_iluvatar.models.deepseek_v41.perf.ivcore30 import model_state as cq_ms

    fused_calls = []
    linear_calls = []
    row_argmax_calls = []

    fake_dspark = SimpleNamespace(
        gather_rows_bf16=lambda h, idx, dst, n: None,
        lm_head_shard_argmax_keys=lambda *a, **kw: fused_calls.append(a[4]),
        row_argmax_bf16_keys=lambda *a, **kw: row_argmax_calls.append(a[2]),
        verify_sharded_keys=lambda *a, **kw: None,
    )
    monkeypatch.setattr(
        target_vocab.TargetVocab, "_init_dspark", lambda self: fake_dspark
    )
    monkeypatch.setattr(
        target_vocab.ixfops,
        "linear",
        lambda x, w, output=None: linear_calls.append((x.shape[0], w.shape[0])),
    )
    monkeypatch.setattr(
        "vllm_iluvatar.v1.worker.prefill_state.configuration.enabled",
        lambda cfg: False,
    )
    import sys
    from importlib.util import find_spec

    pkg_name = "vllm_iluvatar.models.deepseek_v41.perf.ivcore30"
    monkeypatch.setitem(
        sys.modules,
        f"{pkg_name}.dspark",
        SimpleNamespace(
            CQDraftModel=type("CQDraftModel", (), {}),
            install_draft_sampling=lambda spec: None,
        ),
    )
    monkeypatch.setitem(
        sys.modules,
        f"{pkg_name}.layer",
        SimpleNamespace(prepare_cq_layer_weights=lambda layers: None),
    )
    monkeypatch.setattr(
        cq_ms.CQModelState,
        "_target_vocab_all_gather",
        lambda self, runner, group: None,
    )
    if (
        f"{pkg_name}.target_greedy" not in sys.modules
        and find_spec("dsv41_kernels") is None
    ):
        monkeypatch.setitem(
            sys.modules,
            f"{pkg_name}.target_greedy",
            SimpleNamespace(
                _FUSED_MAX_TOKENS=64,
                _TargetGreedyState=lambda: SimpleNamespace(),
                try_sample_target_greedy=lambda *a, **kw: None,
            ),
        )
    monkeypatch.setitem(vars(envs), "VLLM_ILU_V41_TARGET_VOCAB_GREEDY", True)
    monkeypatch.setitem(vars(envs), "VLLM_ILU_DP_VOCAB_GROUP_SIZE", 0)
    monkeypatch.setattr(ilu_envs, "VLLM_ILU_MERGE_DP_SYNC", True)

    group = SimpleNamespace(
        world_size=8,
        rank_in_group=0,
        cpu_group=None,
        device_communicator=SimpleNamespace(
            all_gather_into_tensor=lambda dst, src: None
        ),
    )
    monkeypatch.setattr(target_vocab, "get_dp_group", lambda: group)

    def build_state(state_cls, *, perf_flag: bool, shard_cols: int = 16160):
        monkeypatch.setitem(vars(envs), "VLLM_ILU_DSV41_PERF", perf_flag)
        runner = make_runner()
        runner.vllm_config = default_vllm_config
        runner.vllm_config.parallel_config.data_parallel_size = 8
        runner.vllm_config.scheduler_config.max_num_seqs = 40
        runner.rejection_sampler.num_speculative_steps = 5
        runner.speculator = None
        runner.gather_batch_req_state = Mock()
        captured = []
        runner.execute_model = lambda: captured.append(target_vocab.active_step.get())
        head = ParallelLMHead.__new__(ParallelLMHead)
        torch.nn.Module.__init__(head)
        head.quant_method = UnquantizedEmbeddingMethod()
        head.weight = torch.empty(
            (shard_cols * 8, 16), dtype=torch.bfloat16, device="meta"
        )
        runner.model.lm_head = head
        runner.model.logits_processor = LogitsProcessor(shard_cols * 8)
        state_cls.__new__(state_cls).configure_prefix_reuse(runner)
        runner.execute_model()
        return captured[-1]

    # 1) Ordinary IluDeepseekV41ModelState with PERF=0 + TARGET_VOCAB_GREEDY=1:
    #    must retain fused_limit == 64 (identical to c06c8767).
    plain_tv = build_state(IluDeepseekV41ModelState, perf_flag=False)
    assert plain_tv.capacity == 240 and plain_tv.fused_limit == 64

    # Equal DP (16 reqs/rank -> cap=96): exceeds 64 -> BF16 linear + row_argmax_bf16_keys.
    plain_tv.resolve_capacity(torch.tensor([96] * 8, dtype=torch.int32))
    assert plain_tv.capacity_now == 96
    fused_calls.clear()
    linear_calls.clear()
    row_argmax_calls.clear()
    plain_tv.project(96, use_dspark=True)
    assert (
        fused_calls == []
        and linear_calls == [(768, 16160)]
        and row_argmax_calls == [768]
    )

    # Unbalanced DP (8/16 reqs alternating -> 48/96 crossing 64): exits sharding.
    plain_tv.resolve_capacity(torch.tensor([48, 96] * 4, dtype=torch.int32))
    assert plain_tv.capacity_now == 0

    # Small equal DP (8 reqs/rank -> cap=48 <= 64): stays fused FP32.
    plain_tv.resolve_capacity(torch.tensor([48] * 8, dtype=torch.int32))
    assert plain_tv.capacity_now == 48
    fused_calls.clear()
    linear_calls.clear()
    row_argmax_calls.clear()
    plain_tv.project(48, use_dspark=True)
    assert fused_calls == [384] and linear_calls == [] and row_argmax_calls == []

    # 2) Specialized CQModelState with PERF=1: extends fused_limit to min(240, 256) = 240.
    cq_tv = build_state(cq_ms.CQModelState, perf_flag=True)
    assert cq_tv.capacity == 240 and cq_tv.fused_limit == 240

    # Equal DP (cap=96 <= 240): uses fused FP32 tiled kernel.
    cq_tv.resolve_capacity(torch.tensor([96] * 8, dtype=torch.int32))
    assert cq_tv.capacity_now == 96
    fused_calls.clear()
    linear_calls.clear()
    row_argmax_calls.clear()
    cq_tv.project(96, use_dspark=True)
    assert fused_calls == [768] and linear_calls == [] and row_argmax_calls == []

    # Unbalanced DP (8/16 alternating -> 48/96, both <= 240): stays in fused sharding.
    cq_tv.resolve_capacity(torch.tensor([48, 96] * 4, dtype=torch.int32))
    assert cq_tv.capacity_now == 96

    # Wide shard (> 32768 cols) even under CQModelState stays capped at 64.
    cq_wide_tv = build_state(cq_ms.CQModelState, perf_flag=True, shard_cols=32784)
    assert cq_wide_tv.fused_limit == 64

    # Even CQModelState with PERF=0 does not expand fused_limit.
    cq_off_tv = build_state(cq_ms.CQModelState, perf_flag=False)
    assert cq_off_tv.fused_limit == 64


def test_target_greedy_synthetic_al_r4_guard(monkeypatch, stub_dsv41_kernels_ivcore30):
    from types import SimpleNamespace

    from vllm_iluvatar.models.deepseek_v41.perf.ivcore30 import target_greedy as tg

    def _old_lm_head(
        hidden_states,
        lm_head_weight,
        cu_num_logits,
        workspace,
        out_sampled,
        out_num_sampled,
        out_num_rejected=None,
        *,
        rms_norm_weight=None,
        logits_indices=None,
        draft_token_ids=None,
        input_ids=None,
        positions=None,
        idx_mapping=None,
        seq_lens=None,
        prefill_len=None,
        max_spec_steps=5,
        vocab_size=0,
        rms_eps=1e-6,
        config_id=0,
    ):
        return out_sampled, out_num_sampled, out_num_rejected

    def _new_lm_head(
        *args,
        synthetic_conditional_rates=None,
        seeds=None,
        **kwargs,
    ):
        return args[4], args[5], args[6]

    def _old_verify(
        all_keys,
        rank_row_offset,
        total_rows,
        dp_world_size,
        out_sampled,
        num_tokens,
        num_reqs,
        out_stride,
        *,
        cu_num_logits=None,
        input_ids=None,
        positions=None,
        logits_indices=None,
        idx_mapping=None,
        seq_lens=None,
        prefill_len=None,
        out_num_sampled=None,
        out_num_rejected=None,
    ):
        return out_sampled

    def _new_verify(
        *args,
        synthetic_conditional_rates=None,
        seeds=None,
        **kwargs,
    ):
        return args[4]

    # Decoupled from installed dspark version: test old, new, and partial stubs.
    monkeypatch.setattr(
        tg,
        "dspark",
        SimpleNamespace(
            target_greedy_workspace_bytes=lambda *a: 16,
            lm_head_greedy_reject=_old_lm_head,
            verify_sharded_keys=_old_verify,
        ),
    )
    assert tg._dspark_supports_synthetic_al("lm_head_greedy_reject") is False
    assert tg._dspark_supports_synthetic_al("verify_sharded_keys") is False
    assert tg._dspark_supports_synthetic_al() is False

    # Normal greedy (rates=None) must omit optional kwargs even on old signature.
    handle = tg._TargetGreedyState()
    handle._workspaces[0] = torch.empty(16, dtype=torch.uint8)
    monkeypatch.setattr(tg, "_device_index", lambda dev: 0)
    h = torch.empty((60, 5120), dtype=torch.bfloat16)
    w = torch.empty((128, 5120), dtype=torch.bfloat16)
    cu = torch.zeros((11,), dtype=torch.int32)
    out_s, out_ns, out_nr = tg.lm_head_greedy_reject(
        h, w, cu, handle=handle, max_spec_steps=5
    )
    assert out_s.shape == (10, 6) and out_ns.shape == (10,) and out_nr.shape == (10,)

    # Only lm_head_greedy_reject updated -> verify_sharded_keys must still report False.
    monkeypatch.setattr(
        tg,
        "dspark",
        SimpleNamespace(
            lm_head_greedy_reject=_new_lm_head,
            verify_sharded_keys=_old_verify,
        ),
    )
    assert tg._dspark_supports_synthetic_al("lm_head_greedy_reject") is True
    assert tg._dspark_supports_synthetic_al("verify_sharded_keys") is False
    assert tg._dspark_supports_synthetic_al() is False

    monkeypatch.setattr(
        tg,
        "dspark",
        SimpleNamespace(
            lm_head_greedy_reject=_new_lm_head,
            verify_sharded_keys=_new_verify,
        ),
    )
    assert tg._dspark_supports_synthetic_al() is True


def test_target_vocab_excludes_synthetic_al_for_isolation(
    monkeypatch, default_vllm_config
):
    from vllm.model_executor.layers.logits_processor import LogitsProcessor
    from vllm.model_executor.layers.vocab_parallel_embedding import (
        ParallelLMHead,
        UnquantizedEmbeddingMethod,
    )

    from vllm_iluvatar import envs as ilu_envs
    from vllm_iluvatar.models.deepseek_v41 import target_vocab

    monkeypatch.setattr(ilu_envs, "VLLM_ILU_MERGE_DP_SYNC", True)
    group = Mock(world_size=8, rank_in_group=0)
    group.device_communicator.all_gather_into_tensor = Mock()
    monkeypatch.setattr(target_vocab, "get_dp_group", lambda: group)

    head = ParallelLMHead.__new__(ParallelLMHead)
    torch.nn.Module.__init__(head)
    head.quant_method = UnquantizedEmbeddingMethod()
    head.weight = torch.empty((128, 8), dtype=torch.bfloat16)

    def _build_runner(rates):
        r = make_runner()
        r.vllm_config = default_vllm_config
        r.vllm_config.parallel_config.data_parallel_size = 8
        r.vllm_config.parallel_config.pipeline_parallel_size = 1
        r.vllm_config.parallel_config.tensor_parallel_size = 1
        r.vllm_config.parallel_config.decode_context_parallel_size = 1
        r.vllm_config.parallel_config.prefill_context_parallel_size = 1
        r.vllm_config.scheduler_config.max_num_seqs = 8
        r.vllm_config.lora_config = None
        r.speculator = None
        r.rejection_sampler.num_speculative_steps = 5
        r.rejection_sampler.synthetic_conditional_rates = rates
        r.model.lm_head = head
        r.model.logits_processor = LogitsProcessor(128)
        r.gather_batch_req_state = lambda scheduler_output, dummy_run: (None, 4)
        r.execute_model = lambda: None
        return r

    # Control: rates=None installs the wrapper.
    ctrl = _build_runner(None)
    ctrl_orig = ctrl.sample
    target_vocab.install_target_vocab(ctrl)
    assert ctrl.sample is not ctrl_orig

    # Changing only synthetic_conditional_rates must keep the original sampler.
    guarded = _build_runner(torch.zeros((5,), dtype=torch.float32))
    guarded_orig = guarded.sample
    target_vocab.install_target_vocab(guarded)
    assert guarded.sample is guarded_orig
