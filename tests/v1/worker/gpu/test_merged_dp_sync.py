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
def test_agreement_matches_upstream(monkeypatch, scenario, rank):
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
    monkeypatch.setattr(merged.dist, "all_reduce", reduce)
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


def test_all_idle_dummy_short_circuits_to_zero_tokens(monkeypatch):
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

    monkeypatch.setattr(merged.dist, "all_reduce", reduce)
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
    monkeypatch, active, idle_vote, rank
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

    monkeypatch.setattr(merged.dist, "all_reduce", reduce)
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
        (64, 64, True, 2, False),  # Uniform, wide profiling prefill.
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
    # The draft has no CUDA Graph manager during initial memory profiling.
    if count == 64:
        manager = None
    # V2 drafters omit uniform_decode when reusing the target's agreement.
    token = dp_utils.draft_decode_query_len.set(decode_query_len)
    try:
        _, returned = dp_utils.dispatch_cg_and_sync_dp(
            manager, 2, tokens, count, dp_size=2, dp_rank=0, dp_sync=sync
        )
    finally:
        dp_utils.draft_decode_query_len.reset(token)
    assert returned is sync
    assert published == [expected]
