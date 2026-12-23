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
    votes = {"sharded": (6, 12), "one_shard": (0, 12), "skip": (6, 12)}.get(scenario)
    state = SimpleNamespace(vote=votes[rank], capacity_now=24) if votes else None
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
        assert state.vote == 0
        assert state.capacity_now == (12 if scenario == "sharded" else 0)
    assert get_last_all_ranks_decode_only() == expected
    assert calls == ([] if scenario == "skip" else [(6, 2), (8, 2)])


def test_all_idle_dummy_short_circuits_to_zero_tokens(monkeypatch, mock_exchange):
    from vllm_iluvatar.v1.worker.idle_dummy_state import (
        idle_dummy_batch_scope,
        was_idle_dummy_short_circuited,
    )

    state = SimpleNamespace(vote=6, capacity_now=24)
    monkeypatch.setattr(merged, "target_vocab_step", SimpleNamespace(get=lambda: state))

    def reduce(tensor, group):
        # An idle rank must not advertise a stale target vocabulary vote.
        assert tensor[6, 1].item() == 1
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
    assert state.vote == state.capacity_now == 0
    assert get_last_all_ranks_decode_only() is False


def test_mixed_real_and_idle_dummy_runs_normal_agreement(monkeypatch, mock_exchange):
    from vllm_iluvatar.v1.worker.idle_dummy_state import (
        idle_dummy_batch_scope,
        was_idle_dummy_short_circuited,
    )

    def reduce(tensor, group):
        # Rank 0 is running a real decode batch (row 7 == 0); rank 1 is idle dummy (row 7 == 1).
        tensor[:, 0] = torch.tensor(
            [6, Mode.FULL.value, 6, -1, 0, 1, 1, 0], dtype=torch.int32
        )

    mock_exchange(reduce, 1)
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
        assert was_idle_dummy_short_circuited() is False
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
    "count,agreed,eager,expected",
    [
        (1, 1, False, True),  # Autoregressive decode.
        (4, 4, True, True),  # Multi-token draft.
        (1, None, True, False),  # Ranks disagree.
        (None, None, True, False),  # Mixed prefill and decode.
    ],
)
def test_drafter_reuses_dp_sync_without_uniform_decode(
    monkeypatch, count, agreed, eager, expected
):
    original = dp_utils._ORIGINAL_DISPATCH or upstream.dispatch_cg_and_sync_dp
    monkeypatch.setattr(dp_utils, "_ORIGINAL_DISPATCH", original)
    published = []
    monkeypatch.setattr(dp_utils, "set_last_all_ranks_decode_only", published.append)
    tokens = 2 * (count or 1)
    sync = upstream.DPSyncState(
        num_tokens_across_dp=torch.tensor([tokens, tokens]),
        uniform_token_count=agreed,
        eager=eager,
        num_reqs=2,
    )
    manager = SimpleNamespace(
        dispatch=lambda *args, **kwargs: Desc(
            cg_mode=Mode.FULL, num_tokens=tokens, num_reqs=2
        )
    )
    # V2 drafters omit uniform_decode when reusing the target's agreement.
    _, returned = dp_utils.dispatch_cg_and_sync_dp(
        manager, 2, tokens, count, dp_size=2, dp_rank=0, dp_sync=sync
    )
    assert returned is sync
    assert published == [expected]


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
            (flags, "VLLM_ILU_GLM_MTP_FP8_LM_HEAD", False),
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
