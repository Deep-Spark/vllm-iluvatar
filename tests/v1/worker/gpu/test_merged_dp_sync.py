"""Differential tests against the exact upstream DP agreement protocol."""

import inspect
from types import SimpleNamespace

import pytest
import torch
from vllm.config.compilation import CUDAGraphMode as Mode
from vllm.v1.worker.gpu import dp_utils as upstream
from vllm.v1.worker.gpu.cudagraph_utils import BatchExecutionDescriptor as Desc

from vllm_iluvatar.v1.worker.dp_utils import get_last_all_ranks_decode_only
from vllm_iluvatar.v1.worker.gpu import dp_utils
from vllm_iluvatar.v1.worker.gpu import merged_dp_sync as merged


class _StubTarget:
    def __init__(self, vote: int, idle_vote: int = -1):
        self.vote = vote
        self.idle_vote = idle_vote
        self.idle_seen: list[bool] = []
        self.resolved: list[list[int] | None] = []

    def sync_vote(self, *, idle: bool) -> int:
        self.idle_seen.append(idle)
        return self.idle_vote if idle else self.vote

    def resolve_capacity(self, votes: torch.Tensor | None) -> None:
        self.resolved.append(None if votes is None else votes.tolist())
        self.vote = 0


@pytest.fixture(params=[False, True], ids=["all_reduce", "gather_broadcast"])
def mock_exchange(monkeypatch, request):
    """Exercise both protocols independently of the launch environment."""
    use_gather = request.param
    monkeypatch.setattr(
        merged, "envs", SimpleNamespace(VLLM_ILU_DP_GATHER_BROADCAST=use_gather)
    )

    def install(exchange, rank):
        def all_reduce(tensor, group):
            # The upstream reference always reduces its six metadata rows.
            assert not use_gather or tensor.size(0) == 6
            exchange(tensor, group)

        def gather(tensor, dp_rank, group):
            assert use_gather and dp_rank == rank and group == "test"
            exchange(tensor, group)

        monkeypatch.setattr(merged.dist, "all_reduce", all_reduce)
        monkeypatch.setattr(merged, "_gather_dp_columns", gather)

    return install


@pytest.mark.parametrize(
    "scenario",
    [
        "decode",
        "mixed_vote",
        "mixed_query",
        "eager",
        "empty",
        "skip",
        "varlen",
        "sharded",
        "one_shard",
    ],
)
@pytest.mark.parametrize("rank", [0, 1])
def test_agreement_matches_upstream(monkeypatch, scenario, rank, mock_exchange):
    # Columns represent two different ranks; preserve metadata agreement even
    # when decode votes differ, one rank requests eager, or all ranks are idle.
    data = torch.tensor(
        [
            [6, 12],
            [Mode.FULL.value, Mode.FULL.value],
            [6, 6],
            [-1, -1],
            [0, 0],
            [1, 2],
            [1, 1],
            [0, 0],
        ],
        dtype=torch.int32,
    )
    if scenario == "mixed_vote":
        data[6, 1] = 0
    if scenario == "mixed_query":
        data[2, 1] = 3
    if scenario == "eager":
        data[1, 1] = Mode.NONE.value
    if scenario == "empty":
        data[0] = 0
    if scenario == "varlen":
        data[3] = torch.tensor([6, 8])
    votes = {
        "sharded": (6, 12),
        "one_shard": (0, 12),
        "skip": (6, 12),
    }.get(scenario)
    state = _StubTarget(votes[rank]) if votes else None
    monkeypatch.setattr(merged, "target_vocab_step", SimpleNamespace(get=lambda: state))
    packed = data.clone()
    if votes:
        packed[6] |= torch.tensor(votes, dtype=packed.dtype) << 1
    calls = []

    def reduce(tensor, group):
        calls.append(tuple(tensor.shape))
        expected_data = packed if len(tensor) == len(data) else data[:6]
        assert torch.equal(tensor[:, rank], expected_data[:, rank])
        tensor.copy_(expected_data)

    original = dp_utils._ORIGINAL_SYNC or upstream.sync_cudagraph_and_dp_padding
    mock_exchange(reduce, rank)
    monkeypatch.setattr(
        merged, "get_dp_group", lambda: SimpleNamespace(cpu_group="test")
    )
    monkeypatch.setattr(
        upstream, "get_dp_group", lambda: SimpleNamespace(cpu_group="test")
    )
    for module in (merged, upstream):
        monkeypatch.setattr(
            module, "should_skip_dp_coordination", lambda: scenario == "skip"
        )

    def dispatch(nreq, ntok, uniform, **kwargs):
        return Desc(
            cg_mode=Mode.FULL if uniform else Mode.NONE,
            num_tokens=ntok,
            num_reqs=nreq,
            uniform_token_count=uniform,
        )

    manager = SimpleNamespace(dispatch=dispatch)
    args = dict(
        cudagraph_manager=manager,
        desired_batch_desc=Desc(
            cg_mode=Mode(int(data[1, rank])),
            num_tokens=int(data[0, rank]),
            num_reqs=int(data[5, rank]),
        ),
        num_tokens=int(data[0, rank]),
        num_reqs=int(data[5, rank]),
        uniform_token_count=int(data[2, rank]),
        dp_size=2,
        dp_rank=rank,
        max_query_len=None if data[3, rank] == -1 else int(data[3, rank]),
        uniform_decode=bool(data[6, rank]),
    )
    before = original(**args)
    after = merged.sync_cudagraph_and_dp_padding(**args)
    assert before[0] == after[0]
    if before[1] is None:
        assert after[1] is None
    else:
        for name in before[1].__dataclass_fields__:
            a, b = getattr(before[1], name), getattr(after[1], name)
            assert torch.equal(a, b) if isinstance(a, torch.Tensor) else a == b
    expected = (
        bool(data[6, rank]) if scenario == "skip" else bool(torch.all(data[6] == 1))
    )
    if state is not None:
        assert state.idle_seen == [False]
        assert state.vote == 0
        assert state.resolved == [None if scenario == "skip" else list(votes)]
    assert get_last_all_ranks_decode_only() == expected
    assert calls == ([] if scenario == "skip" else [(6, 2), (8, 2)])


def test_all_idle_dummy_short_circuits_to_zero_tokens(monkeypatch, mock_exchange):
    from vllm_iluvatar.v1.worker.idle_dummy_state import (
        idle_dummy_batch_scope,
        was_idle_dummy_short_circuited,
    )

    state = _StubTarget(vote=6, idle_vote=-1)
    monkeypatch.setattr(merged, "target_vocab_step", SimpleNamespace(get=lambda: state))

    def reduce(tensor, group):
        # An idle rank must not advertise a stale target vocabulary vote.
        assert tensor[6, 1].item() == -1
        # Simulate both DP ranks being in runtime idle_dummy_batch_scope.
        tensor[:, 0] = tensor[:, 1]

    mock_exchange(reduce, 1)
    monkeypatch.setattr(
        merged, "get_dp_group", lambda: SimpleNamespace(cpu_group="test")
    )
    monkeypatch.setattr(merged, "should_skip_dp_coordination", lambda: False)
    manager = SimpleNamespace(
        dispatch=lambda *a, **k: pytest.fail("dispatch should not run when all idle")
    )
    with idle_dummy_batch_scope():
        desc, sync = merged.sync_cudagraph_and_dp_padding(
            cudagraph_manager=manager,
            desired_batch_desc=Desc(cg_mode=Mode.FULL, num_tokens=6, num_reqs=1),
            num_tokens=6,
            num_reqs=1,
            uniform_token_count=6,
            dp_size=2,
            dp_rank=1,
            uniform_decode=True,
        )
        assert was_idle_dummy_short_circuited() is True
    assert desc == Desc(cg_mode=Mode.NONE, num_tokens=0, num_reqs=0)
    assert sync is None
    assert state.idle_seen == [True]
    assert state.resolved == [[-1, -1]]
    assert state.vote == 0
    assert get_last_all_ranks_decode_only() is False


@pytest.mark.parametrize("active, idle_vote", [(6, -1), (0, -1), (6, 0)])
@pytest.mark.parametrize("rank", [0, 1])
def test_mixed_real_and_idle_dummy_runs_normal_agreement(
    monkeypatch, mock_exchange, active, idle_vote, rank
):
    from contextlib import nullcontext

    from vllm_iluvatar.v1.worker.idle_dummy_state import (
        idle_dummy_batch_scope,
        was_idle_dummy_short_circuited,
    )

    state = _StubTarget(vote=active, idle_vote=idle_vote)
    monkeypatch.setattr(merged, "target_vocab_step", SimpleNamespace(get=lambda: state))

    def reduce(tensor, group):
        peer = 1 - rank
        vote = idle_vote if peer else active
        tensor[:, peer] = torch.tensor(
            [6, Mode.FULL.value, 6, -1, 0, 1, 1 | (vote << 1), peer], dtype=torch.int32
        )

    mock_exchange(reduce, rank)
    monkeypatch.setattr(
        merged, "get_dp_group", lambda: SimpleNamespace(cpu_group="test")
    )
    monkeypatch.setattr(merged, "should_skip_dp_coordination", lambda: False)
    manager = SimpleNamespace(
        dispatch=lambda nreq, ntok, uniform, **k: Desc(
            cg_mode=Mode.FULL,
            num_tokens=ntok,
            num_reqs=nreq,
            uniform_token_count=uniform,
        )
    )
    with idle_dummy_batch_scope() if rank else nullcontext():
        desc, sync = merged.sync_cudagraph_and_dp_padding(
            cudagraph_manager=manager,
            desired_batch_desc=Desc(cg_mode=Mode.FULL, num_tokens=6, num_reqs=1),
            num_tokens=6,
            num_reqs=1,
            uniform_token_count=6,
            dp_size=2,
            dp_rank=rank,
            uniform_decode=True,
        )
        assert was_idle_dummy_short_circuited() is False
    assert state.idle_seen == [bool(rank)]
    assert state.resolved == [[active, idle_vote]]
    assert state.vote == 0
    assert desc.num_tokens == 6
    assert desc.cg_mode == Mode.FULL
    assert sync is not None
    assert get_last_all_ranks_decode_only() is True


def test_signature():
    assert inspect.signature(merged.sync_cudagraph_and_dp_padding) == inspect.signature(
        upstream.sync_cudagraph_and_dp_padding
    )


@pytest.mark.parametrize(
    "size, local_decode, agreed, expected",
    [
        (1, True, None, True),
        (1, False, None, False),
        (2, True, 1, True),
        (2, False, 1, False),
        (2, True, None, False),
    ],
)
def test_dispatch_without_collective(monkeypatch, size, local_decode, agreed, expected):
    original = dp_utils._ORIGINAL_DISPATCH or upstream.dispatch_cg_and_sync_dp
    monkeypatch.setattr(dp_utils, "_ORIGINAL_DISPATCH", original)
    published = []
    monkeypatch.setattr(dp_utils, "set_last_all_ranks_decode_only", published.append)
    sync = None
    if size > 1:
        sync = upstream.DPSyncState(
            num_tokens_across_dp=torch.tensor([1, 2]),
            uniform_token_count=agreed,
            eager=True,
            num_reqs=2,
        )
    desc, returned = dp_utils.dispatch_cg_and_sync_dp(
        None,
        1,
        1,
        1,
        size,
        0,
        need_eager=True,
        uniform_decode=local_decode,
        dp_sync=sync,
    )
    assert desc.cg_mode == Mode.NONE
    assert returned is sync
    assert published == [expected]


def test_invalid_reuse_does_not_publish(monkeypatch):
    original = dp_utils._ORIGINAL_DISPATCH or upstream.dispatch_cg_and_sync_dp
    monkeypatch.setattr(dp_utils, "_ORIGINAL_DISPATCH", original)
    published = []
    monkeypatch.setattr(dp_utils, "set_last_all_ranks_decode_only", published.append)
    sync = upstream.DPSyncState(
        num_tokens_across_dp=torch.tensor([1, 2]),
        uniform_token_count=1,
        eager=True,
        num_reqs=2,
    )
    with pytest.raises(AssertionError, match="different batch"):
        dp_utils.dispatch_cg_and_sync_dp(None, 1, 2, 1, 2, 0, dp_sync=sync)
    assert not published


@pytest.mark.parametrize(
    "count,agreed,eager,decode_query_len,expected",
    [
        (1, 1, False, 4, True),  # Subsequent draft decode.
        (2, 2, True, 4, True),  # Shorter verification batch.
        (4, 4, True, 4, True),  # Full verification width.
        (64, 64, True, 4, False),  # Uniform, wide profiling prefill.
        (1, None, True, 4, False),  # Ranks disagree.
        (None, None, True, 4, False),  # Mixed prefill and decode.
        (5, 5, True, None, True),  # Non-autoregressive caller keeps its vote.
    ],
)
def test_drafter_reuses_dp_sync_without_uniform_decode(
    monkeypatch, count, agreed, eager, decode_query_len, expected
):
    original = dp_utils._ORIGINAL_DISPATCH or upstream.dispatch_cg_and_sync_dp
    monkeypatch.setattr(dp_utils, "_ORIGINAL_DISPATCH", original)
    published = []
    monkeypatch.setattr(dp_utils, "set_last_all_ranks_decode_only", published.append)
    reqs = 64 if count == 64 else 2
    tokens = reqs * (count or 1)
    sync = upstream.DPSyncState(
        num_tokens_across_dp=torch.tensor([tokens, tokens]),
        uniform_token_count=agreed,
        eager=eager,
        num_reqs=reqs,
    )
    manager = SimpleNamespace(
        dispatch=lambda *args, **kwargs: Desc(
            cg_mode=Mode.FULL, num_tokens=tokens, num_reqs=reqs
        )
    )
    # The draft has no CUDA Graph manager during initial memory profiling.
    if count == 64:
        manager = None

    # Exercise the actual scope installed by propose, including profiling.
    def dispatch():
        return dp_utils.dispatch_cg_and_sync_dp(
            manager, reqs, tokens, count, dp_size=2, dp_rank=0, dp_sync=sync
        )

    if decode_query_len is None:
        _, returned = dispatch()
    else:
        from vllm_iluvatar.v1.worker.gpu.spec_decode.autoregressive.speculator import (
            make_propose,
        )

        sp = SimpleNamespace(
            num_speculative_steps=decode_query_len - 1, prefill_cudagraph_manager=None
        )
        _, returned = make_propose(lambda self, batch: dispatch())(sp, None)
        assert dp_utils.draft_decode_query_len.get() is None
    assert returned is sync
    assert published == [expected]


@pytest.mark.parametrize(
    "computed,drafts,expected",
    [
        ((0, 0), (0, 0), False),  # Two fresh four-token prompts.
        ((4, 0), (3, 0), False),  # Verification mixed with a fresh prompt.
        ((3, 3), (3, 3), True),  # One-token extensions with placeholder drafts.
        ((4, 4), (3, 3), True),  # Full MTP verification.
    ],
)
def test_equal_width_draft_reuses_target_eligibility(
    monkeypatch, computed, drafts, expected
):
    import numpy as np
    from vllm.v1.worker.gpu.model_runner import GPUModelRunner
    from vllm.v1.worker.utils import get_uniform_decode_token_count

    from vllm_iluvatar.v1.worker.gpu.spec_decode.autoregressive.speculator import (
        make_propose,
    )

    runner = SimpleNamespace(
        decode_query_len=4,
        adaptive_verification=None,
        use_pp=False,
        pcp_manager=None,
        req_states=SimpleNamespace(
            req_id_to_index={"a": 0, "b": 1},
            prefill_len=SimpleNamespace(np=np.array([4, 4])),
            num_computed_prefill_tokens=np.array(computed),
        ),
    )
    schedule = SimpleNamespace(
        num_scheduled_tokens={"a": 4, "b": 4},
        total_num_scheduled_tokens=8,
        scheduled_spec_decode_tokens={
            key: [1] * n for key, n in zip(("a", "b"), drafts, strict=True) if n
        },
    )
    batch, count = GPUModelRunner.gather_batch_req_state(runner, schedule, False)
    sync = upstream.DPSyncState(
        num_tokens_across_dp=torch.tensor([8, 8]),
        uniform_token_count=count,
        eager=True,
        num_reqs=2,
    )
    original = dp_utils._ORIGINAL_DISPATCH or upstream.dispatch_cg_and_sync_dp
    monkeypatch.setattr(dp_utils, "_ORIGINAL_DISPATCH", original)
    votes = []
    monkeypatch.setattr(dp_utils, "set_last_all_ranks_decode_only", votes.append)

    def propose(self, input_batch):
        width = get_uniform_decode_token_count(
            2, 8, 4, input_batch.decode_graph_eligible
        )
        assert width == count == (4 if expected else None)
        dp_utils.dispatch_cg_and_sync_dp(None, 2, 8, width, 2, 0, dp_sync=sync)

    sp = SimpleNamespace(num_speculative_steps=3, prefill_cudagraph_manager=None)
    make_propose(propose)(sp, batch)
    assert votes == [expected]
    assert dp_utils.draft_decode_query_len.get() is None


def _check_dp_agreement(rank, dist, tp_size):
    from vllm.v1.worker.gpu.spec_decode.mtp.speculator import MTPSpeculator

    from vllm_iluvatar.distributed import dp_vocab_projection as projection

    class TestWeight(torch.Tensor):
        @property
        def is_cuda(self):
            # Keep this two-rank Gloo test on the CPU.
            return True

    def missing_layer():
        raise KeyError("78")

    group = SimpleNamespace(world_size=2, cpu_group=dist.group.WORLD, ranks=[0, 1])
    parallel = SimpleNamespace(
        data_parallel_rank=1 - rank,
        data_parallel_size=2,
        tensor_parallel_size=tp_size,
        pipeline_parallel_size=1,
        distributed_executor_backend="mp",
    )
    scheduler = SimpleNamespace(max_num_seqs=8)
    config = SimpleNamespace(
        parallel_config=parallel, scheduler_config=scheduler, use_v2_model_runner=True
    )
    draft_config = SimpleNamespace(enforce_eager=True)
    target = SimpleNamespace(
        weight=torch.empty(64, 128, dtype=torch.bfloat16).as_subclass(TestWeight),
        quant_method=projection.UnquantizedEmbeddingMethod(),
        tp_size=tp_size,
    )
    head = SimpleNamespace(
        weight=torch.empty(64, 128, dtype=torch.float8_e4m3fn),
        weight_scale=torch.ones(64),
        tp_size=tp_size,
    )
    draft_model = SimpleNamespace(get_dp_vocab_fp8_head=lambda: head)
    draft = MTPSpeculator.__new__(MTPSpeculator)
    draft.num_speculative_steps = 3
    draft.use_local_argmax_reduction = False
    draft.speculative_config = draft_config
    draft.model = draft_model
    runner = SimpleNamespace(
        speculator=draft,
        model=SimpleNamespace(
            lm_head=target, logits_processor=SimpleNamespace(head_dtype=None)
        ),
        scheduler_config=scheduler,
        model_state=SimpleNamespace(num_new_sampled_tokens_per_step=1),
    )
    flags = SimpleNamespace(
        VLLM_ILU_MERGE_DP_SYNC=True,
        VLLM_ILU_DP_GATHER_BROADCAST=True,
        VLLM_ILU_DP_VOCAB_GROUP_SIZE=2,
        VLLM_ILU_GLM_MTP_FP8_LM_HEAD=True,
    )
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(merged, "get_dp_group", lambda: group)
        patch.setattr(projection, "get_dp_group", lambda: group)
        patch.setattr(
            projection, "get_tp_group", lambda: SimpleNamespace(world_size=tp_size)
        )
        patch.setattr(projection, "get_pp_group", lambda: SimpleNamespace(world_size=1))
        patch.setattr(merged, "envs", flags)
        merged.validate_dp_sync_config(config, runner)
        for owner, name, other in [
            (flags, "VLLM_ILU_MERGE_DP_SYNC", False),
            (flags, "VLLM_ILU_DP_GATHER_BROADCAST", False),
            (flags, "VLLM_ILU_DP_VOCAB_GROUP_SIZE", 0),
            (parallel, "tensor_parallel_size", 3 - tp_size),
            (parallel, "distributed_executor_backend", "ray"),
            (draft_config, "enforce_eager", False),
            (draft_model, "get_dp_vocab_fp8_head", lambda: None),
            (draft_model, "get_dp_vocab_fp8_head", missing_layer),
            (head, "weight", torch.empty(32, 128)),
            (head, "weight", head.weight.t().contiguous().t()),
            (head, "weight", head.weight[:1].expand_as(head.weight)),
            (head, "weight_scale", None),
            (head, "weight_scale", torch.ones(64, device="meta")),
            (head, "weight_scale", torch.ones(64, dtype=torch.float16)),
            (head, "weight_scale", torch.ones(63)),
            (head, "weight_scale", torch.ones(128)[::2]),
            (target, "weight", target.weight.half()),
            (target, "weight", target.weight.t().contiguous().t()),
            (runner.speculator, "use_local_argmax_reduction", True),
            (runner.speculator, "num_speculative_steps", 1),
            (scheduler, "max_num_seqs", 4),
            (runner.model_state, "num_new_sampled_tokens_per_step", 2),
        ]:
            with pytest.MonkeyPatch.context() as mismatch:
                if rank == 1:
                    mismatch.setattr(owner, name, other)
                with pytest.raises(ValueError, match="Incompatible DP collective"):
                    merged.validate_dp_sync_config(config, runner)
        for bad in (1, -1, 2):
            parallel.data_parallel_rank = bad if rank == 1 else 1
            with pytest.raises(ValueError, match="Invalid logical DP ranks"):
                merged.validate_dp_sync_config(config, runner)
        parallel.data_parallel_rank = rank
        runner.speculator.num_speculative_steps = 1
        merged.validate_dp_sync_config(config, runner)


def _check_gather_columns(rank, init_method):
    from datetime import timedelta

    import torch.distributed as dist

    dist.init_process_group(
        "gloo",
        rank=rank,
        world_size=2,
        init_method=init_method,
        timeout=timedelta(seconds=45),
    )
    try:
        for tp_size in (1, 2):
            _check_dp_agreement(rank, dist, tp_size)
        for dp_rank in (rank, 1 - rank):
            for offset in (0, 1, 15):
                # Include mixed idle, signed query bounds and packed vocab votes.
                tensor = torch.zeros((8, 2), dtype=torch.int32)
                tensor[:, dp_rank] = torch.tensor(
                    [offset, 1, 4, -1, 0, rank, (rank << 1) | 1, dp_rank]
                )
                reference = tensor.clone()
                dist.all_reduce(reference)
                merged._gather_dp_columns(tensor, dp_rank, dist.group.WORLD)
                assert torch.equal(tensor, reference)
    finally:
        dist.destroy_process_group()


@pytest.mark.skipif(not torch.distributed.is_gloo_available(), reason="Gloo required")
def test_gather_dp_columns_matches_gloo_sum(tmp_path):
    torch.multiprocessing.spawn(
        _check_gather_columns,
        args=((tmp_path / "rendezvous").as_uri(),),
        nprocs=2,
    )


def test_validate_dp_sync_config_dspark_ignores_glm_fp8_mtp_flag(monkeypatch):
    """Non-GLM dense-head models ignore VLLM_ILU_GLM_MTP_FP8_LM_HEAD but still reject head mismatch."""
    from types import SimpleNamespace

    from vllm_iluvatar.distributed import dp_vocab_projection as projection
    from vllm_iluvatar.v1.worker.gpu import merged_dp_sync as merged

    class TestWeight(torch.Tensor):
        @property
        def is_cuda(self):
            return True

    class DSparkSpeculator:
        num_speculative_steps = 1
        use_local_argmax_reduction = False
        speculative_config = SimpleNamespace(enforce_eager=True)
        _draft_topk = None

        def __init__(self, target_head):
            self.model = SimpleNamespace(lm_head=target_head)

    def _make_config_and_runner(dp_rank: int, weight_dtype: torch.dtype):
        parallel = SimpleNamespace(
            data_parallel_size=2,
            data_parallel_rank=dp_rank,
            tensor_parallel_size=1,
            pipeline_parallel_size=1,
            distributed_executor_backend="mp",
        )
        scheduler = SimpleNamespace(max_num_seqs=8)
        config = SimpleNamespace(
            parallel_config=parallel,
            scheduler_config=scheduler,
            use_v2_model_runner=True,
        )
        target = SimpleNamespace(
            weight=torch.empty(64, 128, dtype=weight_dtype).as_subclass(TestWeight),
            quant_method=projection.UnquantizedEmbeddingMethod(),
            tp_size=1,
        )
        runner = SimpleNamespace(
            speculator=DSparkSpeculator(target),
            model=SimpleNamespace(
                lm_head=target,
                logits_processor=SimpleNamespace(head_dtype=None),
            ),
            scheduler_config=scheduler,
            model_state=SimpleNamespace(num_new_sampled_tokens_per_step=1),
        )
        return config, runner

    group = SimpleNamespace(world_size=2, cpu_group=object(), ranks=[0, 1])
    monkeypatch.setattr(merged, "get_dp_group", lambda: group)
    monkeypatch.setattr(projection, "get_dp_group", lambda: group)
    monkeypatch.setattr(
        projection, "get_tp_group", lambda: SimpleNamespace(world_size=1)
    )
    monkeypatch.setattr(
        projection, "get_pp_group", lambda: SimpleNamespace(world_size=1)
    )

    # Collect per-rank settings without needing a live multi-process Gloo group.
    def _capture_single_rank(rank: int, fp8_flag: bool, weight_dtype: torch.dtype):
        cfg, runner = _make_config_and_runner(rank, weight_dtype)
        flags = SimpleNamespace(
            VLLM_ILU_MERGE_DP_SYNC=True,
            VLLM_ILU_DP_GATHER_BROADCAST=False,
            VLLM_ILU_DP_VOCAB_GROUP_SIZE=2,
            VLLM_ILU_GLM_MTP_FP8_LM_HEAD=fp8_flag,
        )
        monkeypatch.setattr(merged, "envs", flags)
        captured: dict = {}

        def _fake_gather(out, obj, group=None):
            captured["obj"] = obj
            out[0] = obj
            out[1] = (1 - obj[0], obj[1])

        monkeypatch.setattr(merged.dist, "all_gather_object", _fake_gather)
        merged.validate_dp_sync_config(cfg, runner)
        return captured["obj"]

    r0 = _capture_single_rank(0, True, torch.bfloat16)
    r1 = _capture_single_rank(1, False, torch.bfloat16)
    assert "fp8_mtp" not in r0[1]
    assert r0[1] == r1[1]

    # Run validation with both ranks present and opposite GLM flags -> must pass.
    cfg0, runner0 = _make_config_and_runner(0, torch.bfloat16)
    monkeypatch.setattr(
        merged,
        "envs",
        SimpleNamespace(
            VLLM_ILU_MERGE_DP_SYNC=True,
            VLLM_ILU_DP_GATHER_BROADCAST=False,
            VLLM_ILU_DP_VOCAB_GROUP_SIZE=2,
            VLLM_ILU_GLM_MTP_FP8_LM_HEAD=True,
        ),
    )

    def _two_rank_gather(peer_obj):
        def _gather(out, obj, group=None):
            out[0] = obj
            out[1] = peer_obj

        return _gather

    monkeypatch.setattr(merged.dist, "all_gather_object", _two_rank_gather(r1))
    merged.validate_dp_sync_config(cfg0, runner0)

    # Actual projection capability mismatch (target weight dtype differs) -> must reject.
    r1_bad = _capture_single_rank(1, True, torch.float16)
    monkeypatch.setattr(merged.dist, "all_gather_object", _two_rank_gather(r1_bad))
    with pytest.raises(ValueError, match="Incompatible DP collective"):
        merged.validate_dp_sync_config(cfg0, runner0)


def test_drafter_reusing_non_decode_target_dp_sync_keeps_decode_only_false(
    monkeypatch,
):
    from dataclasses import replace

    original = dp_utils._ORIGINAL_DISPATCH or upstream.dispatch_cg_and_sync_dp
    monkeypatch.setattr(dp_utils, "_ORIGINAL_DISPATCH", original)
    published = []
    monkeypatch.setattr(dp_utils, "set_last_all_ranks_decode_only", published.append)

    # Simulate _dummy_run(num_tokens=1952, num_reqs=32): uniform_token_count=61
    # across all DP ranks, while the target explicitly voted uniform_decode=False.
    target_sync = upstream.DPSyncState(
        num_tokens_across_dp=torch.tensor([1952, 1952]),
        uniform_token_count=61,
        eager=True,
        num_reqs=32,
    )
    object.__setattr__(target_sync, "_ilu_all_ranks_decode_only", False)

    # Draft _prefill reuses target_sync directly and omits uniform_decode:
    # must preserve False rather than routing 1952 tokens into NVSM LL decode.
    _, prefill_sync = dp_utils.dispatch_cg_and_sync_dp(
        None,
        32,
        1952,
        61,
        dp_size=2,
        dp_rank=0,
        need_eager=True,
        dp_sync=target_sync,
    )
    assert prefill_sync is target_sync
    assert published == [False]

    # Draft _multi_step_decode builds a 1-token-per-req DPSyncState via replace():
    # must be treated as uniform decode.
    decode_sync = replace(
        target_sync,
        num_tokens_across_dp=torch.tensor([32, 32]),
        uniform_token_count=1,
        eager=False,
    )
    manager = SimpleNamespace(
        dispatch=lambda *args, **kwargs: Desc(
            cg_mode=Mode.FULL, num_tokens=32, num_reqs=32
        )
    )
    _, returned_decode = dp_utils.dispatch_cg_and_sync_dp(
        manager,
        32,
        32,
        1,
        dp_size=2,
        dp_rank=0,
        dp_sync=decode_sync,
    )
    assert returned_decode is decode_sync
    assert published == [False, True]


def test_target_decode_vote_still_vetoed_when_dp_ranks_disagree_on_query_len(
    monkeypatch,
):
    original = dp_utils._ORIGINAL_DISPATCH or upstream.dispatch_cg_and_sync_dp
    monkeypatch.setattr(dp_utils, "_ORIGINAL_DISPATCH", original)
    published = []
    monkeypatch.setattr(dp_utils, "set_last_all_ranks_decode_only", published.append)

    # Both ranks voted uniform_decode=True, so merged_dp_sync initially stamped
    # True, but Rank 0 has 4 spec tokens/req while Rank 1 has 1 token/req so
    # synced.uniform_token_count fell back to None -> decode_only MUST be False.
    disagreed_sync = upstream.DPSyncState(
        num_tokens_across_dp=torch.tensor([8, 2]),
        uniform_token_count=None,
        eager=True,
        num_reqs=2,
    )
    object.__setattr__(disagreed_sync, "_ilu_all_ranks_decode_only", True)
    monkeypatch.setattr(
        upstream,
        "sync_cudagraph_and_dp_padding",
        lambda *args, **kwargs: (
            Desc(cg_mode=Mode.NONE, num_tokens=8, num_reqs=2),
            disagreed_sync,
        ),
    )

    _, synced = dp_utils.dispatch_cg_and_sync_dp(
        None,
        2,
        8,
        4,
        dp_size=2,
        dp_rank=0,
        need_eager=True,
        uniform_decode=True,
        dp_sync=None,
    )
    assert synced is disagreed_sync
    assert published == [False]
    assert getattr(synced, "_ilu_all_ranks_decode_only", None) is False


@pytest.mark.parametrize("target_decode_vote", [False, True])
def test_ubatch_return_path_stamps_decode_only_and_guards_drafter_reuse(
    monkeypatch, mock_exchange, target_decode_vote
):
    original = dp_utils._ORIGINAL_DISPATCH or upstream.dispatch_cg_and_sync_dp
    monkeypatch.setattr(dp_utils, "_ORIGINAL_DISPATCH", original)
    monkeypatch.setattr(merged, "target_vocab_step", SimpleNamespace(get=lambda: None))
    monkeypatch.setattr(
        merged, "get_dp_group", lambda: SimpleNamespace(cpu_group="test")
    )
    monkeypatch.setattr(merged, "should_skip_dp_coordination", lambda: False)
    monkeypatch.setattr(merged, "check_ubatch_thresholds", lambda *_a, **_k: True)
    monkeypatch.setattr(merged, "get_num_ubatches", lambda _cfg: 2)

    uniform_tok = 1 if target_decode_vote else 64
    total_tok = 32 * uniform_tok

    def reduce(tensor, group):
        tensor[:, 1] = tensor[:, 0]

    mock_exchange(reduce, 0)
    ubatch_desc, ubatch_sync = merged.sync_cudagraph_and_dp_padding(
        cudagraph_manager=None,
        desired_batch_desc=Desc(cg_mode=Mode.NONE, num_tokens=total_tok, num_reqs=32),
        num_tokens=total_tok,
        num_reqs=32,
        uniform_token_count=uniform_tok,
        dp_size=2,
        dp_rank=0,
        max_query_len=uniform_tok,
        parallel_config=SimpleNamespace(),
        allow_ubatching=True,
        uniform_decode=target_decode_vote,
    )
    assert ubatch_desc.num_ubatches == 2
    assert ubatch_sync is not None
    assert (
        getattr(ubatch_sync, "_ilu_all_ranks_decode_only", None) is target_decode_vote
    )

    published = []
    monkeypatch.setattr(dp_utils, "set_last_all_ranks_decode_only", published.append)
    _, reused = dp_utils.dispatch_cg_and_sync_dp(
        None,
        32,
        total_tok,
        uniform_tok,
        dp_size=2,
        dp_rank=0,
        need_eager=True,
        dp_sync=ubatch_sync,
    )
    assert reused is ubatch_sync
    assert published == [target_decode_vote]


def test_dp_sync_reuse_with_none_uniform_token_count_never_claims_decode_only(
    monkeypatch,
):
    original = dp_utils._ORIGINAL_DISPATCH or upstream.dispatch_cg_and_sync_dp
    monkeypatch.setattr(dp_utils, "_ORIGINAL_DISPATCH", original)
    published = []
    monkeypatch.setattr(dp_utils, "set_last_all_ranks_decode_only", published.append)

    # A reused DPSyncState with uniform_token_count=None (mixed/non-uniform
    # batch) must NEVER publish decode_only=True even if stamped True.
    mixed_sync = upstream.DPSyncState(
        num_tokens_across_dp=torch.tensor([9, 5]),
        uniform_token_count=None,
        eager=True,
        num_reqs=2,
    )
    object.__setattr__(mixed_sync, "_ilu_all_ranks_decode_only", True)

    _, returned_dp2 = dp_utils.dispatch_cg_and_sync_dp(
        None,
        2,
        9,
        None,
        dp_size=2,
        dp_rank=0,
        need_eager=True,
        dp_sync=mixed_sync,
    )
    assert returned_dp2 is mixed_sync
    assert published == [False]

    # Even at dp_size=1, omitting uniform_decode with a stamped dp_sync and
    # uniform_token_count=None must not fabricate uniform_decode=True.
    _, returned_dp1 = dp_utils.dispatch_cg_and_sync_dp(
        None,
        2,
        9,
        None,
        dp_size=1,
        dp_rank=0,
        need_eager=True,
        dp_sync=mixed_sync,
    )
    assert returned_dp1 is None
    assert published == [False, False]
