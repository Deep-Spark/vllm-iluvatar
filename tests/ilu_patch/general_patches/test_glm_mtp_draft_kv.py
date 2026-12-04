# SPDX-License-Identifier: Apache-2.0
"""V1 worker decisions and their effect on shared and retained MTP pages."""

import pickle
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest
import torch
from vllm.v1.outputs import ModelRunnerOutput
from vllm.v1.spec_decode.eagle import EagleProposer
from vllm.v1.worker.gpu_input_batch import CachedRequestState, InputBatch
from vllm.v1.worker.gpu_model_runner import AsyncGPUModelRunnerOutput, GPUModelRunner

from tests.ilu_patch.general_patches.test_glm_mtp_streaming import (
    add,
    complete,
    make_engine,
    params,
    raw,
)
from vllm_iluvatar.v1.spec_decode.glm_mtp import install_draft_kv_hooks


def test_padded_backup_uses_each_discarded_rows_scheduled_successor(monkeypatch):
    from triton.runtime.interpreter import InterpretedFunction
    from vllm.v1.spec_decode import llm_base_proposer, utils

    def interpret(*args, **kwargs):
        InterpretedFunction(utils.eagle_prepare_next_token_padded_kernel.fn)[(3,)](
            *args, **kwargs
        )

    monkeypatch.setattr(
        llm_base_proposer, "_eagle_prepare_next_token_padded", interpret
    )
    proposer = object.__new__(EagleProposer)
    buf = torch.zeros(3, dtype=torch.int32)
    proposer.backup_next_token_ids = SimpleNamespace(
        np=buf.numpy(), gpu=buf, copy_to_gpu=Mock()
    )
    proposer.input_ids = buf
    mask = torch.tensor([True, True, True])
    runner = SimpleNamespace(
        drafter=proposer,
        sample_tokens=Mock(),
        _input_fits_in_drafter=Mock(return_value=True),
        discard_request_mask=SimpleNamespace(np=mask.numpy()),
        optimistic_seq_lens_cpu=torch.tensor([2, 1024, 2048]),
    )
    install_draft_kv_hooks(runner)
    batch = SimpleNamespace(
        req_ids=["short", "a", "b"],
        num_reqs=3,
        vocab_size=9000,
        num_tokens_no_spec=np.array([4, 4097, 4097]),
    )
    requests = {
        name: CachedRequestState(
            name, list(range(length)), [], None, None, ([],), 0, []
        )
        for name, length in zip(batch.req_ids, batch.num_tokens_no_spec.tolist())
    }
    samples = torch.tensor([[5, -1], [7, -1], [8, -1]], dtype=torch.int32)
    result, counts = proposer.prepare_next_token_ids_padded(
        samples, requests, batch, mask
    )
    cpu = proposer.prepare_next_token_ids_cpu(
        [[], [], []], requests, batch, {"short": 2, "a": 1024, "b": 2048}
    )
    assert result.tolist() == cpu.tolist() == [2, 1024, 2048]
    assert counts.tolist() == [0, 0, 0]
    assert batch.num_tokens_no_spec.tolist() == [4, 4097, 4097]
    assert buf.tolist() == [2, 1024, 2048]


@pytest.mark.skipif(
    not torch.cuda.is_available(), reason="requires the V1 async device copy stream"
)
def test_async_copy_preserves_its_own_draft_write_confirmation():
    proposer = SimpleNamespace(propose=Mock(), prepare_next_token_ids_padded=Mock())
    stream = torch.cuda.Stream()

    def sample(run_draft):
        if run_draft:
            proposer.propose()
        return AsyncGPUModelRunnerOutput(
            ModelRunnerOutput(["s"], {"s": 0}),
            torch.tensor([[7]], dtype=torch.int32, device="cuda"),
            None,
            [],
            stream,
            32,
        )

    runner = SimpleNamespace(
        sample_tokens=sample, drafter=proposer, _input_fits_in_drafter=Mock()
    )
    install_draft_kv_hooks(runner)
    # Both batches have been launched before the first asynchronous copy is read.
    batches = [runner.sample_tokens(True), runner.sample_tokens(False)]
    for batch, expected in zip(batches, [True, False]):
        packet = pickle.loads(pickle.dumps(batch.get_output()))
        assert packet.sampled_token_ids == [[7]]
        assert packet._ilu_draft_kv_written is expected


def make_worker(padded=True):
    """A persistent native V1 runner with controlled model and sampler outputs."""
    runner = object.__new__(GPUModelRunner)
    runner.requests = {}
    runner.device = torch.device("cpu")
    runner.num_spec_tokens = 3
    runner.effective_drafter_max_model_len = 8192
    runner.speculative_config = Mock(disable_padded_drafter_batch=not padded)
    runner.speculative_config.use_dflash.return_value = False
    runner.speculative_config.use_eagle.return_value = True
    runner.speculative_config.use_ngram_gpu.return_value = False
    runner.parallel_config = SimpleNamespace(data_parallel_size=2)
    runner.drafter = object.__new__(EagleProposer)
    runner.test_forward = Mock(return_value=torch.empty((1, 0), dtype=torch.int32))
    runner.drafter.propose = runner.test_forward
    runner.drafter.dummy_run = Mock()
    runner.propose_draft_token_ids = lambda *args: runner.drafter.propose()
    runner._update_states_after_model_execute = Mock()
    runner._copy_draft_token_ids_to_cpu = Mock()
    runner.finalize_kv_connector = runner.eplb_step = Mock()
    runner.valid_sampled_token_count_event = runner.kv_connector_output = None
    runner.use_async_scheduling = runner.supports_mm_inputs = False
    install_draft_kv_hooks(runner)
    return runner


def worker_packet(step, samples, max_seq_len, padded=True, runner=None):
    """Run sample_tokens and its real fit gate, including DP dummy forward."""
    if runner is None:
        runner = make_worker(padded)
    req_ids = list(step.num_scheduled_tokens)
    runner.execute_model_state = (
        step,
        None,
        None,
        SimpleNamespace(max_seq_len=max_seq_len),
        None,
        None,
        None,
        None,
        None,
        None,
    )
    runner.input_batch = SimpleNamespace(req_ids=req_ids, sampling_metadata=None)
    for req_id in step.finished_req_ids:
        runner.requests.pop(req_id, None)
    runner.requests.update(dict.fromkeys(req_ids))
    runner.test_forward.reset_mock()
    runner.drafter.dummy_run.reset_mock()
    runner._sample = Mock(
        return_value=SimpleNamespace(
            sampled_token_ids=torch.ones((len(req_ids), 1), dtype=torch.int32)
        )
    )
    runner._bookkeeping_sync = Mock(
        return_value=(
            None,
            None,
            None,
            samples,
            {},
            req_ids,
            {k: i for i, k in enumerate(req_ids)},
            [],
        )
    )
    result = runner.sample_tokens(None)
    assert result._ilu_draft_kv_written == (runner.test_forward.call_count == 1)
    assert runner.drafter.dummy_run.call_count == (not result._ilu_draft_kv_written)
    # The multiprocess executor hands a pickled packet to the scheduler.
    return pickle.loads(pickle.dumps(result))


def check_replayed_worker_input(monkeypatch, step, prompt, asynchronous):
    from vllm.v1.worker import gpu_model_runner

    monkeypatch.setattr(
        gpu_model_runner, "get_pp_group", lambda: SimpleNamespace(is_last_rank=True)
    )
    runner = object.__new__(GPUModelRunner)
    runner.use_async_scheduling = runner.use_async_spec_decode = asynchronous
    runner.prev_num_draft_tokens = SimpleNamespace(np=np.zeros(2, dtype=np.int32))
    runner.speculative_config = None
    runner.late_interaction_runner = Mock()
    runner._on_request_state_removed = (
        runner._process_encoder_cache_scheduler_output
    ) = Mock()
    runner._may_reorder_batch = runner._zero_block_ids = Mock()
    runner.num_prompt_logprobs = {}
    batch = runner.input_batch = InputBatch(
        max_num_reqs=2,
        max_model_len=512,
        max_num_batched_tokens=512,
        device=torch.device("cpu"),
        vocab_size=8192,
        block_sizes=[64],
        kernel_block_sizes=[64],
        max_num_blocks_per_req=[8],
        num_spec_tokens=3,
    )
    state = CachedRequestState(
        "writer",
        prompt.copy(),
        [],
        params(2),
        None,
        ([7, 6, 5, 4, 3],),
        len(prompt),
        [-1 if asynchronous else 550],
    )
    runner.requests = {"writer": state}
    batch.add_request(state)
    batch.refresh_metadata()
    runner._update_states(step)
    index = batch.req_id_to_index["writer"]
    assert batch.num_computed_tokens_cpu[index] == 0
    assert batch.token_ids_cpu[index, : len(prompt) + 1].tolist() == prompt + [550]
    assert state.block_ids == step.scheduled_cached_reqs.new_block_ids[0]


@pytest.mark.parametrize("asynchronous", [False, True])
@pytest.mark.parametrize("padded", [True, False])
@pytest.mark.parametrize("caching", [False, True])
def test_skipped_mixed_batch_replays_its_own_hole(
    monkeypatch, asynchronous, padded, caching
):
    import vllm.envs as envs

    monkeypatch.setattr(envs, "VLLM_USE_V2_MODEL_RUNNER", False)
    core = make_engine(asynchronous, caching)
    runner = make_worker(padded)
    sched = core.scheduler
    long = add(core, [500] * 8189, params(2), "long", False)
    while long.num_computed_tokens < 8189:
        step = sched.schedule()
        complete(sched, step, [[501]] if long.num_computed_tokens >= 8189 else [[]])

    ids = list(range(257))
    short = add(core, ids.copy(), params(2), "writer")
    peer, _ = core.preprocess_add_request(raw("reader", ids.copy(), params(2)))

    def hit():
        return sched.kv_cache_manager.get_computed_blocks(peer)[1]

    step = sched.schedule()
    assert set(step.num_scheduled_tokens) == {"writer", "long"}
    assert max(long.num_computed_tokens, short.num_computed_tokens) >= 8190
    assert hit() == 0
    packet = worker_packet(
        step,
        [[550] for _ in step.num_scheduled_tokens],
        long.num_computed_tokens,
        runner=runner,
    )
    assert not packet._ilu_draft_kv_written
    sched.update_from_output(step, packet)
    assert hit() == 0
    # The first real draft query reads no missing history. The sampled target
    # result of the skipped batch remains part of the replayed prompt.
    step = sched.schedule()
    assert list(step.num_scheduled_tokens) == ["writer"]
    assert short.num_computed_tokens - step.num_scheduled_tokens["writer"] == 0
    assert step.num_scheduled_tokens["writer"] == 258
    assert step.scheduled_cached_reqs.all_token_ids["writer"] == ids + [550]
    check_replayed_worker_input(monkeypatch, step, ids, asynchronous)
    packet = worker_packet(step, [[551]], short.num_computed_tokens, runner=runner)
    assert packet._ilu_draft_kv_written
    sched.update_from_output(step, packet)
    assert list(short.output_token_ids) == [550, 551]
    assert short.num_preemptions == 1
    assert hit() == (192 if caching else 0)


@pytest.mark.parametrize("asynchronous", [False, True])
def test_partial_prefill_publishes_only_the_contiguous_verified_prefix(
    monkeypatch, asynchronous
):
    import vllm.envs as envs

    monkeypatch.setattr(envs, "VLLM_USE_V2_MODEL_RUNNER", False)
    core = make_engine(asynchronous)
    sched = core.scheduler
    sched.max_num_scheduled_tokens = 1024
    ids = list(range(4097))
    req = add(core, ids.copy(), params(3), "first", False)
    peer, _ = core.preprocess_add_request(raw("peer", ids[:-1] + [8000], params(3)))

    def hit():
        return sched.kv_cache_manager.get_computed_blocks(peer)[1]

    # The second worker packet carries no write confirmation. An already
    # scheduled third chunk may finish normally without filling that hole.
    first, second = sched.schedule(), sched.schedule()
    assert req.num_in_flight_tokens == 2048
    complete(sched, first, [[]])
    assert hit() == 960
    third = sched.schedule()
    complete(sched, second, [[]], draft_kv_written=None)
    complete(sched, third, [[]])
    assert hit() == 960
    # Automatic replay can adopt verified pages and rebuild the missing suffix.
    step = sched.schedule()
    start = req.num_computed_tokens - step.num_scheduled_tokens["first"]
    assert 0 < start <= 1024
    complete(sched, step, [[]])
    assert hit() >= 1920


@pytest.mark.parametrize("padded", [False, True])
def test_already_dispatched_worker_cannot_read_a_hole(padded):
    runner = make_worker(padded)

    def step(ids, max_len, *, resumed=(), new=()):
        scheduled = SimpleNamespace(
            num_scheduled_tokens=dict.fromkeys(ids, 1),
            finished_req_ids=set(),
            total_num_scheduled_tokens=len(ids),
            scheduled_cached_reqs=SimpleNamespace(resumed_req_ids=set(resumed)),
            scheduled_new_reqs=[SimpleNamespace(req_id=i) for i in new],
        )
        return worker_packet(scheduled, [[23] for _ in ids], max_len, runner=runner)

    assert not step(
        ["long", "short"], 8190, new=["long", "short"]
    )._ilu_draft_kv_written
    assert step(["other"], 17, new=["other"])._ilu_draft_kv_written
    # Both this target step and its successor were sent before the scheduler
    # got the first result. Native fit alone would now allow the draft read.
    assert not step(["short", "peer"], 261, new=["peer"])._ilu_draft_kv_written
    assert runner.drafter.dummy_run.call_count == 1
    assert not step(["peer"], 32)._ilu_draft_kv_written
    assert step(["short"], 258, resumed=["short"])._ilu_draft_kv_written
    assert step(["peer"], 36, new=["peer"])._ilu_draft_kv_written


@pytest.mark.parametrize("asynchronous", [False, True])
def test_long_blocker_allows_target_progress_then_one_replay(monkeypatch, asynchronous):
    import vllm.envs as envs

    monkeypatch.setattr(envs, "VLLM_USE_V2_MODEL_RUNNER", False)
    core = make_engine(asynchronous)
    core.vllm_config.speculative_config.draft_model_config = SimpleNamespace(
        max_model_len=264
    )
    runner = make_worker()
    runner.effective_drafter_max_model_len = 264
    sched = core.scheduler
    long = add(core, list(range(300)), params(5), "long", False)
    short = add(core, list(range(129)), params(8), "short", False)
    emitted = []
    for i in range(8):
        step = sched.schedule()
        end = max(
            sched.requests[k].num_computed_tokens for k in step.num_scheduled_tokens
        )
        packet = worker_packet(
            step, [[400 + i] for _ in step.num_scheduled_tokens], end, runner=runner
        )
        if not long.is_finished():
            assert not packet._ilu_draft_kv_written and short.num_preemptions == 0
        else:
            assert packet._ilu_draft_kv_written and short.num_preemptions == 1
        out = sched.update_from_output(step, packet)[0]
        emitted.extend(
            token
            for row in out.outputs
            if row.request_id == "short"
            for token in row.new_token_ids
        )
    assert emitted == list(range(400, 408))
    assert short.is_finished() and long.num_preemptions == 0


@pytest.mark.parametrize("caching", [False, True])
def test_recovery_delivers_inflight_target_tokens_once(monkeypatch, caching):
    import vllm.envs as envs

    monkeypatch.setattr(envs, "VLLM_USE_V2_MODEL_RUNNER", False)
    core = make_engine(True, caching)
    sched = core.scheduler
    runner = make_worker()
    long = add(core, [500] * 8189, params(2), "long", False)
    while long.num_computed_tokens < 8189:
        st = sched.schedule()
        complete(sched, st, [[501]] if long.num_computed_tokens >= 8189 else [[]])
    short = add(core, list(range(257)), params(4), "short", False)
    initial = sched.schedule()
    initial_end = long.num_computed_tokens
    late = sched.schedule()
    assert "short" in late.num_scheduled_tokens
    late_end = max(
        sched.requests[k].num_computed_tokens for k in late.num_scheduled_tokens
    )
    packets = [
        worker_packet(st, [[tok] for _ in st.num_scheduled_tokens], end, runner=runner)
        for st, tok, end in ((initial, 550, initial_end), (late, 551, late_end))
    ]
    assert all(not p._ilu_draft_kv_written for p in packets)
    emitted = []

    def deliver(st, packet):
        out = sched.update_from_output(st, packet)
        emitted.extend(
            tok
            for batch in out.values()
            for row in batch.outputs
            if row.request_id == "short"
            for tok in row.new_token_ids
        )

    deliver(initial, packets[0])
    drain = sched.schedule()
    assert (
        "short" not in drain.num_scheduled_tokens and short.num_stale_output_tokens > 0
    )
    deliver(late, packets[1])
    assert emitted == [550, 551] and not short.num_stale_output_tokens
    replay = sched.schedule()
    assert short.num_computed_tokens - replay.num_scheduled_tokens["short"] == 0
    assert replay.num_scheduled_tokens["short"] == 259
    assert replay.scheduled_cached_reqs.all_token_ids["short"] == list(range(257)) + [
        550,
        551,
    ]
    packet = worker_packet(replay, [[552]], short.num_computed_tokens, runner=runner)
    assert packet._ilu_draft_kv_written
    deliver(replay, packet)
    assert emitted == [550, 551, 552] and short.num_preemptions == 1
