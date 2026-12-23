# SPDX-License-Identifier: Apache-2.0
"""Exercise the pinned scheduler and front-end with controlled MTP3 worker outputs."""

import asyncio
from collections import defaultdict
from concurrent.futures import Future
from copy import deepcopy
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, Mock

import pytest
import torch
from vllm.config import CacheConfig, DeviceConfig, SchedulerConfig, VllmConfig
from vllm.engine.protocol import StreamingInput
from vllm.sampling_params import (
    RequestOutputKind,
    SamplingParams,
    StructuredOutputsParams,
)
from vllm.utils.hashing import get_hash_fn_by_name
from vllm.v1.core.kv_cache_utils import get_request_block_hasher, init_none_hash
from vllm.v1.core.sched.async_scheduler import AsyncScheduler
from vllm.v1.core.sched.scheduler import Scheduler
from vllm.v1.engine import EngineCoreRequest, FinishReason
from vllm.v1.engine.async_llm import AsyncLLM
from vllm.v1.engine.core import EngineCore
from vllm.v1.engine.output_processor import OutputProcessor
from vllm.v1.kv_cache_interface import KVCacheConfig, KVCacheGroupSpec, MLAAttentionSpec
from vllm.v1.outputs import KVConnectorOutput, LogprobsTensors, ModelRunnerOutput
from vllm.v1.request import RequestStatus
from vllm.v1.structured_output import StructuredOutputManager

from vllm_iluvatar.ilu_patch.general_patches.models.glm_moe_dsa import (
    patch_glm_mtp_prefix_cache,
)


def make_engine(asynchronous, caching=True, *, num_gpu_blocks=256):
    patch_glm_mtp_prefix_cache.register()
    config = VllmConfig(device_config=DeviceConfig("cpu"))
    model = config.model_config = MagicMock()
    model.hf_text_config.model_type = "glm_moe_dsa"
    model.max_model_len = 8192
    model.skip_tokenizer_init = True
    model.is_multimodal_model = model.supports_multimodal_inputs = False
    model.is_encoder_decoder = model.is_diffusion = (
        model.enable_return_routed_experts
    ) = False
    model.return_sampling_mask = False
    spec = config.speculative_config = MagicMock()
    spec.method = "mtp"
    spec.draft_model_config = None
    spec.num_speculative_tokens = 3
    spec.parallel_drafting = False
    spec.max_num_new_slots_for_drafting = 0
    spec.num_speculative_tokens_per_batch_size = None
    spec.use_eagle.return_value = spec.use_eagle_block_drop.return_value = True
    spec.use_multi_module_mtp.return_value = False
    config.cache_config = CacheConfig(block_size=64, enable_prefix_caching=caching)
    config.cache_config.num_gpu_blocks = num_gpu_blocks
    config.scheduler_config = SchedulerConfig(
        max_num_batched_tokens=2048,
        max_num_seqs=16,
        max_model_len=8192,
        is_encoder_decoder=False,
        long_prefill_token_threshold=1024,
        async_scheduling=asynchronous,
        watermark=0.0,
    )
    group = KVCacheGroupSpec(
        ["layer"],
        MLAAttentionSpec(
            block_size=64,
            num_kv_heads=1,
            head_size=128,
            dtype=torch.bfloat16,
        ),
    )
    engine = object.__new__(EngineCore)
    engine.vllm_config = config
    engine.mm_receiver_cache = None
    hash_fn = get_hash_fn_by_name("sha256")
    init_none_hash(hash_fn)
    engine.request_block_hasher = (
        get_request_block_hasher(64, hash_fn) if caching else None
    )
    cls = AsyncScheduler if asynchronous else Scheduler
    engine.scheduler = cls(
        config,
        KVCacheConfig(num_gpu_blocks, [], [group]),
        structured_output_manager=StructuredOutputManager(config),
        log_stats=False,
        block_size=64,
        hash_block_size=64,
    )
    return engine


def raw(name, ids, params, resumable=False):
    return EngineCoreRequest(
        request_id=name,
        external_req_id=name,
        prompt_token_ids=ids,
        mm_features=None,
        sampling_params=params,
        pooling_params=None,
        arrival_time=0.0,
        lora_request=None,
        cache_salt=None,
        data_parallel_rank=None,
        resumable=resumable,
    )


def params(limit=16, **kwargs):
    return SamplingParams(
        max_tokens=limit,
        ignore_eos=True,
        detokenize=False,
        output_kind=RequestOutputKind.DELTA,
        **kwargs,
    )


def add(engine, ids, sampling, name="session", resumable=True):
    req, _ = engine.preprocess_add_request(raw(name, ids, sampling, resumable))
    engine.scheduler.add_request(req)
    return req


def complete(scheduler, step, samples, *, draft_kv_written=True, **kwargs):
    ids = list(step.num_scheduled_tokens)
    output = ModelRunnerOutput(
        req_ids=ids,
        req_id_to_index={name: i for i, name in enumerate(ids)},
        sampled_token_ids=samples,
        **kwargs,
    )
    if draft_kv_written is not None:
        output._ilu_draft_kv_written = draft_kv_written
    return scheduler.update_from_output(step, output)


async def open_stream(core, defaults):
    frontend = object.__new__(AsyncLLM)
    frontend.vllm_config = core.vllm_config
    frontend.model_config = core.vllm_config.model_config
    frontend.output_processor = OutputProcessor(None, log_stats=False)
    frontend.log_requests = False
    frontend._run_output_handler = Mock()
    frontend.check_admission = Mock()
    frontend.get_supported_tasks = AsyncMock(return_value=("generate",))
    frontend.input_processor = Mock()
    frontend.input_processor.process_inputs.side_effect = (
        lambda request_id, prompt, params, resumable=False, **_: raw(
            request_id, prompt["prompt_token_ids"], params, resumable
        )
    )
    inputs, accepted = asyncio.Queue(), asyncio.Queue()

    async def submit(req):
        # EngineCore normally receives a separate object across its IPC boundary.
        processed, _ = core.preprocess_add_request(deepcopy(req))
        core.scheduler.add_request(processed)
        accepted.put_nowait(True)

    async def chunks():
        while (value := await inputs.get()) is not None:
            yield value

    frontend.engine_core = Mock()
    frontend.engine_core.add_request_async = submit
    queue = await frontend._add_streaming_input_request("session", chunks(), defaults)

    async def send(ids, sampling):
        inputs.put_nowait(
            StreamingInput({"type": "token", "prompt_token_ids": list(ids)}, sampling)
        )
        await asyncio.wait_for(accepted.get(), 2)

    return frontend.output_processor, queue, inputs, send


@pytest.mark.parametrize("asynchronous", [False, True])
@pytest.mark.parametrize("caching", [False, True])
@pytest.mark.parametrize(
    "suffix", [[41887], [41887, 123], "same", [41887] + list(range(131))]
)
@pytest.mark.parametrize("stop_at", [1, 2, 3, 4])
@pytest.mark.parametrize("reason", [FinishReason.STOP, FinishReason.LENGTH])
def test_verified_stop_splices_only_confirmed_physical_rows(
    asynchronous, caching, suffix, stop_at, reason
):
    engine = make_engine(asynchronous, caching)
    scheduler = engine.scheduler
    manager = scheduler.kv_cache_manager
    initial = list(range(61))
    proposals = [201, 202, 203, 204]
    limits = (
        params(stop_token_ids=[proposals[stop_at - 1]])
        if reason == FinishReason.STOP
        else params(1 + stop_at)
    )
    req = add(engine, initial.copy(), limits)
    complete(scheduler, scheduler.schedule(), [[150]])
    req.spec_token_ids = proposals[:3].copy()
    step = scheduler.schedule()
    assert step.num_scheduled_tokens == {"session": 4}
    assert step.scheduled_spec_decode_tokens["session"] == proposals[:3]
    physical = {}

    def write_rows(tokens, start, end):
        blocks = manager.get_blocks("session").blocks[0]
        for i in range(start, end):
            slot = (blocks[i // 64].block_id, i % 64)
            physical[slot] = (tokens[i], tokens[i + 1])

    # Feed the actual verified input and successors to the indexed physical slots.
    known = initial + [150] + proposals
    write_rows(known, 0, 65)
    results = complete(scheduler, step, [proposals.copy()])
    assert results[0].outputs[0].new_token_ids == proposals[:stop_at]
    assert results[0].outputs[0].finish_reason == reason
    splice = min(req.num_computed_tokens, len(initial) + 1 + stop_at)
    if stop_at == 1:
        assert splice == (62 if asynchronous else 63)
    if suffix == "same":
        suffix = [known[splice], 123]
    prompt = known[:splice] + suffix
    add(engine, suffix.copy(), params())
    assert list(req.all_token_ids) == prompt
    resumed = scheduler.schedule()
    work = resumed.num_scheduled_tokens["session"]
    start = req.num_computed_tokens - work
    assert 0 <= start < len(prompt)
    blocks = manager.get_blocks("session").blocks[0]
    for i in range(start):
        assert physical[blocks[i // 64].block_id, i % 64] == (prompt[i], prompt[i + 1])
    write_rows(prompt + [951], start, len(prompt))
    complete(scheduler, resumed, [[951]])
    peer, _ = engine.preprocess_add_request(raw("peer", prompt.copy(), params()))
    cached, hit, _ = manager.get_computed_blocks(peer)
    for i in range(hit):
        page = cached.blocks[0][i // 64].block_id
        assert physical[page, i % 64] == (prompt[i], prompt[i + 1])
    if len(suffix) == 132:
        assert hit == (128 if caching else 0)


@pytest.mark.parametrize("asynchronous", [False, True])
def test_healthy_empty_chunk_publishes_when_another_request_loses_a_page(asynchronous):
    engine = make_engine(asynchronous)
    scheduler = engine.scheduler
    manager = scheduler.kv_cache_manager
    bad = add(engine, [999] * 4097, params(), "failed", False)
    complete(scheduler, scheduler.schedule(), [[]])
    ids = list(range(4097))
    healthy = add(engine, ids, params(), "healthy", False)
    peer, _ = engine.preprocess_add_request(raw("peer", ids, params()))
    step = scheduler.schedule()
    assert step.num_scheduled_tokens == {"failed": 1024, "healthy": 1024}
    failed_page = manager.get_blocks("failed").blocks[0][0].block_id
    assert manager.get_computed_blocks(peer)[1] == 0
    complete(
        scheduler,
        step,
        [[], []],
        kv_connector_output=KVConnectorOutput(invalid_block_ids={failed_page}),
    )
    assert bad.num_computed_tokens == 0
    assert healthy.num_computed_tokens == 1024
    assert manager.get_computed_blocks(peer)[1] == 960


def prompt_scores(ids, kind):
    # Distinct prefix-dependent scores expose missing, duplicated, or reordered rows.
    values = -torch.tensor(ids[:-1]).cumsum(0).float() / 16
    if kind == "fixed":
        return {"prompt_token_id_logprobs_dict": {"session": values[:, None]}}
    tokens = torch.tensor(ids[1:])
    return {
        "prompt_logprobs_dict": {
            "session": LogprobsTensors(
                torch.stack((tokens, tokens + 100), 1),
                torch.stack((values, values - 1), 1),
                torch.ones_like(tokens),
            )
        }
    }


def assert_prompt_scores(answer, ids, kind):
    assert answer.prompt_token_ids == ids
    accumulated = 0
    scores = []
    for token in ids[:-1]:
        accumulated += token
        scores.append(-accumulated / 16)
    if kind == "fixed":
        assert answer.prompt_token_id_logprobs.shape == (len(ids) - 1, 1)
        assert answer.prompt_token_id_logprobs[:, 0].tolist() == scores
    else:
        assert answer.prompt_logprobs[0] is None
        assert len(answer.prompt_logprobs) == len(ids)
        for row, token, score in zip(
            answer.prompt_logprobs[1:], ids[1:], scores, strict=True
        ):
            assert row[token].logprob == score
            assert row[token + 100].logprob == score - 1


@pytest.mark.parametrize("kind", ["fixed", "top"])
@pytest.mark.parametrize("slow", [False, True])
@pytest.mark.parametrize("queued", [False, True])
@pytest.mark.parametrize(
    "outputs, asynchronous, early_stop",
    [
        ([13], False, False),
        ([13, 14, 15], False, False),
        ([13, 14], False, True),
        ([13, 14], True, True),
    ],
)
def test_client_receives_each_turns_prompt_and_scores(
    kind, slow, queued, outputs, asynchronous, early_stop
):
    async def run():
        core = make_engine(asynchronous)
        scheduler = core.scheduler
        settings = (
            {"prompt_logprob_token_ids": [13]}
            if kind == "fixed"
            else {"prompt_logprobs": 1}
        )
        processor, queue, sent, submit = await open_stream(core, params(3, **settings))
        input_task = queue._input_stream_task

        async def send(ids, limit, with_scores=True):
            await submit(ids, params(limit, **(settings if with_scores else {})))

        delivered = []

        def read_available():
            while (item := queue.get_nowait()) is not None:
                delivered.append(item)

        def run_turn(output, expected, with_scores=True, verify=False):
            for idx, token in enumerate(output):
                req = scheduler.requests["session"]
                assert list(req.prompt_token_ids) == expected
                sample = [token]
                if verify and idx == 1:
                    sample = [14, 15, 16, 17]
                    req.spec_token_ids = sample[:3]
                step = scheduler.schedule()
                scores = (
                    prompt_scores(expected, kind) if idx == 0 and with_scores else {}
                )
                result = complete(scheduler, step, [sample], **scores)
                assert result[0].outputs[0].new_token_ids == [token]
                processor.process_outputs(result[0].outputs)
                if not slow:
                    read_available()

        original = [10, 11, 12]
        retained_output = outputs if early_stop and not asynchronous else outputs[:-1]
        second = original + retained_output + [18, 19]
        third = second + [21]
        try:
            first_scored = len(outputs) > 1
            await send(original, len(outputs), first_scored)
            if queued:
                await send([18, 19], 1)
                await send([21], 2)
            run_turn(outputs, original, first_scored, early_stop)
            if not queued:
                await send([18, 19], 1)
            run_turn([20], second)
            if not queued:
                await send([21], 2)
            run_turn([22, 23], third)
            sent.put_nowait(None)
            await asyncio.wait_for(input_task, 2)
            if slow:
                delivered.append(await asyncio.wait_for(queue.get(), 2))
            read_available()
            # The native terminal sentinel may be coalesced with the last delta.
            assert delivered[-1].finished
            scored = [
                a
                for a in delivered
                if a.prompt_token_id_logprobs is not None or a.prompt_logprobs
            ]
            expected_prompts = (
                [original, second, third] if first_scored else [second, third]
            )
            assert len(scored) == len(expected_prompts)
            assert delivered[0].prompt_token_ids == original
            for answer, expected in zip(scored, expected_prompts, strict=True):
                assert_prompt_scores(answer, expected, kind)
            assert [
                t
                for a in delivered
                for completion in a.outputs
                for t in completion.token_ids
            ] == [*outputs, 20, 22, 23]
            if slow:
                assert [
                    list(a.outputs[0].token_ids) for a in delivered if a.outputs
                ] == [outputs, [20], [22, 23]]
            assert queue.get_nowait() is None and not queue.ready.is_set()
        finally:
            queue.close()
            await asyncio.gather(input_task, return_exceptions=True)

    asyncio.run(run())


def test_stalled_collector_wakes_waiters_and_preserves_errors_and_cancellation():
    from vllm.v1.engine.output_processor import STREAM_FINISHED

    from vllm_iluvatar.v1.engine.output_processor import GlmStreamingOutputCollector

    async def exercise():
        queue = GlmStreamingOutputCollector(RequestOutputKind.DELTA, "stream")
        reader = asyncio.create_task(queue.get())
        await asyncio.sleep(0)
        queue.put(STREAM_FINISHED)
        queue.end_turn()
        assert await asyncio.wait_for(reader, 2) is STREAM_FINISHED
        assert not queue.ready.is_set()

        queue.put(STREAM_FINISHED)
        queue.end_turn()
        queue.put(ValueError("input failed"))
        with pytest.raises(ValueError, match="input failed"):
            await queue.get()
        assert queue.get_nowait() is None
        assert not queue.ready.is_set()

        task = asyncio.create_task(asyncio.Event().wait())
        queue._input_stream_task = task
        queue.close()
        with pytest.raises(asyncio.CancelledError):
            await task

    asyncio.run(exercise())


@pytest.mark.parametrize(
    "mode", [RequestOutputKind.DELTA, RequestOutputKind.CUMULATIVE]
)
@pytest.mark.parametrize("queued", [False, True])
def test_slow_reader_preserves_scores_tokens_metrics_and_owned_snapshots(mode, queued):
    from vllm.v1.outputs import LogprobsLists

    async def exercise():
        core = make_engine(False)
        sched = core.scheduler
        sched.spec_decode_metrics_level = "detailed"
        defaults = params(1)
        defaults.output_kind = mode
        proc, queue, inputs, send = await open_stream(core, defaults)
        task = queue._input_stream_task
        # Deliberately reuse chunk parameters whose mode differs from the stream.
        plain = params(1)
        plain.output_kind = (
            RequestOutputKind.CUMULATIVE if queue.aggregate else RequestOutputKind.DELTA
        )
        fixed = params(
            4, logprob_token_ids=[72], prompt_logprob_token_ids=[5], flat_logprobs=True
        )
        wide = params(1, logprobs=3)
        chunks = [([10, 11, 12], plain), ([18, 19], fixed), ([23], wide), ([24], plain)]
        prompts = [
            [10, 11, 12],
            [10, 11, 12, 18, 19],
            [10, 11, 12, 18, 19, 15, 16, 17, 23],
        ]
        tokens = [[13], [15, 16, 17, 18], [20], [25]]
        try:
            if queued:
                for ids, sp in chunks:
                    await send(ids, sp)
            for turn, (ids, sp) in enumerate(chunks):
                if not queued:
                    await send(ids, sp)
                steps = ([15], [16, 17, 18]) if turn == 1 else (tokens[turn],)
                for idx, generated in enumerate(steps):
                    scores = {}
                    if turn == 1 and not idx:
                        scores = prompt_scores(prompts[1], "fixed")
                    if sp.num_logprobs is not None:
                        ids = [
                            [
                                t,
                                *(
                                    sp.logprob_token_ids
                                    or range(100, 100 + sp.num_logprobs)
                                ),
                            ]
                            for t in generated
                        ]
                        data = torch.tensor(ids)
                        scores["logprobs"] = LogprobsLists(
                            data.numpy(),
                            (-data.float()).numpy(),
                            torch.ones(len(ids), dtype=torch.long).numpy(),
                        )
                    if turn == 1 and idx:
                        sched.requests["session"].spec_token_ids = [16, 17, 91]
                    out = complete(sched, sched.schedule(), [list(generated)], **scores)
                    proc.process_outputs(out[0].outputs)
            inputs.put_nowait(None)
            await asyncio.wait_for(task, 2)
            delivered = []
            while (item := queue.get_nowait()) is not None:
                if item.outputs:
                    delivered.append(item)
            assert len(delivered) == 4
            assert [a.prompt_token_ids for a in delivered[:3]] == prompts
            for i, item in enumerate(delivered):
                expected = tokens[i] if queue.aggregate else sum(tokens[: i + 1], [])
                assert list(item.outputs[0].token_ids) == expected
            assert_prompt_scores(delivered[1], prompts[1], "fixed")
            assert list(delivered[1].outputs[0].logprobs[-1]) == [18, 72]
            assert list(delivered[2].outputs[0].logprobs[-1]) == [20, 100, 101, 102]
            assert delivered[3].outputs[0].logprobs is None
            if not queue.aggregate:
                assert not delivered[1].outputs[0].logprobs[0]
                assert delivered[1].outputs[0].cumulative_logprob is None
            metric = delivered[1].outputs[0].spec_decode_metrics.to_dict()
            assert (
                metric["num_accepted_draft_tokens"],
                metric["num_draft_tokens"],
            ) == (2, 3)
            assert delivered[-1].finished
            assert plain.output_kind != defaults.output_kind
        finally:
            queue.close()
            await asyncio.gather(task, return_exceptions=True)

    asyncio.run(exercise())


@pytest.mark.parametrize("asynchronous", [False, True])
@pytest.mark.parametrize("queued", [False, True])
@pytest.mark.parametrize("caching", [False, True])
def test_stale_terminal_output_requeues_exactly_once(asynchronous, queued, caching):
    core = make_engine(asynchronous, caching)
    s = core.scheduler
    req = add(core, [10, 11, 12], params(1))
    if queued:
        add(core, [18, 19], params(1))
    step = s.schedule()
    s.running.remove(req)
    s._preempt_request(req, 1.0)
    complete(s, step, [[13]])
    if not queued:
        add(core, [18, 19], params(1))
    step = s.schedule()
    assert list(req.all_token_ids) == req.prompt_token_ids == [10, 11, 12, 18, 19]
    assert step.scheduled_new_reqs[0].prompt_token_ids == req.prompt_token_ids
    assert step.num_scheduled_tokens == {"session": 5}
    assert s.running.count(req) == 1
    complete(s, step, [[20]])
    add(core, [0], params(1), resumable=False)
    assert "session" not in s.requests and s.num_waiting_for_streaming_input == 0


@pytest.mark.parametrize("queued", [False, True])
@pytest.mark.parametrize("asynchronous", [False, True])
def test_context_exhaustion_emits_every_turn_releases_kv_and_keeps_peer_running(
    queued, asynchronous
):
    core = make_engine(asynchronous)
    s = core.scheduler
    s.max_model_len = 8
    session = add(core, [1, 2, 3], params(1))

    def continuations():
        add(core, [4, 5, 6, 7, 8], params(1))
        add(core, [9], params(1))
        add(core, [0], params(1), resumable=False)

    if queued:
        continuations()
    assert complete(s, s.schedule(), [[10]])[0].outputs[0].new_token_ids == [10]
    if not queued:
        continuations()
    add(core, [11], params(1), name="peer", resumable=False)
    step = s.schedule()
    assert step.num_scheduled_tokens == {"peer": 1}
    result = complete(s, step, [[12]])[0].outputs
    assert [
        (out.new_token_ids, out.finish_reason, out.stop_reason)
        for out in result
        if out.request_id == "session"
    ] == [
        ([], FinishReason.LENGTH, "max_model_len"),
        ([], FinishReason.LENGTH, "max_model_len"),
    ]
    assert [out.new_token_ids for out in result if out.request_id == "peer"] == [[12]]
    assert not s.requests and s.num_waiting_for_streaming_input == 0
    assert not s.kv_cache_manager.get_blocks(session.request_id).blocks[0]


def test_legacy_runner_registers_resumed_prompt_score_width(monkeypatch):
    from vllm.utils import torch_utils
    from vllm.v1 import outputs
    from vllm.v1.sample.sampler import Sampler
    from vllm.v1.worker.gpu_model_runner import GPUModelRunner

    from vllm_iluvatar.v1.worker.streaming import install_prompt_score_update

    with torch._dynamo.config.patch(disable=True):
        runner = object.__new__(GPUModelRunner)
        runner.input_batch = Mock(vocab_size=256)
        runner.input_batch.req_id_to_index = {"session": 0}
        runner.query_start_loc = SimpleNamespace(np=torch.tensor([0]))
        runner.device = torch.device("cpu")
        runner.model = Mock()
        runner.model.compute_logits.side_effect = lambda states: states
        runner.model_config = SimpleNamespace(logprobs_mode="raw_logits")
        runner.sampler = Sampler()
        runner._sync_device = Mock()
        monkeypatch.setattr(torch_utils, "PIN_MEMORY", False)
        monkeypatch.setattr(outputs, "PIN_MEMORY", False)
        runner.late_interaction_runner = Mock()
        runner.uses_mrope = False
        runner.num_prompt_logprobs = {}
        runner.requests = {
            "session": SimpleNamespace(output_token_ids=[], generator=None)
        }
        install_prompt_score_update(runner)
        hook = runner._update_streaming_request
        install_prompt_score_update(runner)
        assert runner._update_streaming_request is hook
        for width in (1, -1, None):
            data = SimpleNamespace(
                prompt_token_ids=[1, 2, 3],
                mm_features=[],
                prompt_embeds=None,
                sampling_params=params(prompt_logprobs=width),
                pooling_params=None,
                block_ids=[[9]],
                num_computed_tokens=0,
            )
            runner.requests["session"].in_progress_prompt_logprobs_cpu = object()
            state = runner._update_streaming_request("session", data)
            assert state.in_progress_prompt_logprobs_cpu is None
            assert runner.num_prompt_logprobs == (
                {} if width is None else {"session": 256 if width == -1 else width}
            )
            if width == 1:
                logits = torch.arange(15, dtype=torch.float32).view(3, 5)
                rows = runner._get_prompt_logprobs_dict(logits, {"session": 3})[
                    "session"
                ]
                assert rows.logprob_token_ids.tolist() == [[2, 4], [3, 4]]
                assert rows.logprobs.tolist() == [[2, 4], [8, 9]]
                assert not runner.num_prompt_logprobs


@pytest.mark.parametrize("queued", [False, True])
@pytest.mark.parametrize("choice", [None, "no"])
def test_continuation_uses_its_precompiled_grammar_and_keeps_previous_stop_reason(
    queued, choice
):
    core = make_engine(False)
    core.structured_output_manager = Mock()
    s = core.scheduler

    # Only backend grammar compilation is replaced. Keep the actual request
    # and native grammar readiness and completion transitions.
    def compile_grammar(req):
        req.structured_output_request._grammar = Mock()

    core.structured_output_manager.grammar_init.side_effect = compile_grammar
    session = add(
        core,
        [10, 11],
        params(
            1,
            structured_outputs=StructuredOutputsParams(choice=["yes"]),
            stop_token_ids=[13],
        ),
    )

    def resume():
        return add(
            core,
            [18],
            params(
                1,
                structured_outputs=StructuredOutputsParams(choice=[choice])
                if choice
                else None,
            ),
        )

    if queued:
        continuation = resume()
    step = s.schedule()
    first = complete(s, step, [[13]])[0].outputs[0]
    assert first.stop_reason == 13
    if not queued:
        continuation = resume()
    assert session.structured_output_request is continuation.structured_output_request
    assert session.use_structured_output == bool(choice)
    assert session.status == (
        RequestStatus.WAITING_FOR_STRUCTURED_OUTPUT_GRAMMAR
        if choice
        else RequestStatus.WAITING
    )
    last = complete(s, s.schedule(), [[20]])[0].outputs[0]
    assert last.finish_reason == FinishReason.LENGTH and last.stop_reason is None


@pytest.mark.parametrize("abort", [False, True])
def test_first_exhausted_turn_can_finish_without_worker_tokens(abort):
    core = make_engine(True)
    s = core.scheduler
    s.max_model_len = 4
    s.finished_req_ids_dict = defaultdict(set)
    req = add(core, [0, 1, 2, 3], params(1))
    step = s.schedule()
    assert not step.num_scheduled_tokens
    batch = complete(s, step, [])[0]
    assert not batch.finished_requests
    out = batch.outputs[0]
    assert (
        out.finish_reason == FinishReason.LENGTH and out.stop_reason == "max_model_len"
    )
    assert req.status == RequestStatus.FINISHED_LENGTH_CAPPED
    assert not s.requests and s.num_waiting_for_streaming_input == 0
    # One real slot is enough for a peer before the full stream closes.
    s.max_num_active_reqs = s.max_num_running_reqs = 1
    add(core, [1], params(1), name="peer", resumable=False)
    step = s.schedule()
    assert step.num_scheduled_tokens == {"peer": 1}
    complete(s, step, [[12]])
    add(core, [5], params(1))
    assert s.has_requests()
    more = complete(s, s.schedule(), [])[0].outputs[0]
    assert more.new_token_ids == [] and more.prefill_stats.num_prompt_tokens == 5
    if abort:
        s.finish_requests(["session"], RequestStatus.FINISHED_ABORTED)
    else:
        add(core, [0], params(1), resumable=False)
    assert not s.requests and s.num_waiting_for_streaming_input == 0
    assert s.has_requests()
    assert complete(s, s.schedule(), [])[0].finished_requests == {"session"}
    assert not s.has_requests()


@pytest.mark.parametrize("asynchronous", [False, True])
@pytest.mark.parametrize("queued_third", [False, True])
@pytest.mark.parametrize("close_input", [False, True])
def test_grammar_failure_finishes_stream_once(asynchronous, queued_third, close_input):
    async def run():
        core = make_engine(asynchronous)
        sched = core.scheduler
        sched.finished_req_ids_dict = defaultdict(set)
        core.structured_output_manager = Mock()

        def fail_compile(request):
            future = Future()
            future.set_exception(ValueError("invalid grammar"))
            request.structured_output_request.grammar = future

        core.structured_output_manager.grammar_init.side_effect = fail_compile
        proc, queue, inputs, send = await open_stream(core, params(1))
        task = queue._input_stream_task
        try:
            await send([10, 11], params(1))
            await send(
                [12],
                params(1, structured_outputs=StructuredOutputsParams(choice=["x"])),
            )
            if queued_third:
                await send([13], params(1))
            if close_input:
                inputs.put_nowait(None)
                await asyncio.wait_for(asyncio.shield(task), 2)
            released = []
            acknowledged = []
            for _ in range(4):
                if not sched.has_requests():
                    break
                step = sched.schedule()
                for packet in complete(
                    sched, step, [[14]] if step.num_scheduled_tokens else []
                ).values():
                    released.extend(packet.finished_requests or ())
                    if not close_input and any(
                        out.finish_reason == FinishReason.ERROR
                        for out in packet.outputs
                    ):
                        # A continuation crosses the error reply on the wire.
                        assert "session" not in released
                        await send([99], params(1))
                        assert not sched.requests
                    action = proc.process_outputs(packet.outputs)
                    if action.reqs_to_abort:
                        acknowledged.extend(action.reqs_to_abort)
                        sched.finish_requests(
                            action.reqs_to_abort, RequestStatus.FINISHED_ABORTED
                        )
            first = await asyncio.wait_for(queue.get(), 2)
            error = await asyncio.wait_for(queue.get(), 2)
            assert (first.finished, first.outputs[0].token_ids) == (False, [14])
            assert (error.finished, error.outputs[0].finish_reason) == (True, "error")
            assert not error.outputs[0].token_ids and queue.get_nowait() is None
            assert not sched.has_requests() and not sched.requests
            assert not proc.request_states and not proc.external_req_ids
            assert acknowledged == released == ["session"]
            await asyncio.wait_for(asyncio.gather(task, return_exceptions=True), 2)
        finally:
            queue.close()
            await asyncio.gather(task, return_exceptions=True)

    asyncio.run(run())


@pytest.mark.parametrize("queued", [False, True])
@pytest.mark.parametrize("first_includes", [False, True])
@pytest.mark.parametrize(
    "kind", [RequestOutputKind.DELTA, RequestOutputKind.CUMULATIVE]
)
def test_each_turn_can_choose_whether_to_emit_its_stop_token(
    queued, first_includes, kind
):
    from tokenizers import Tokenizer, decoders, models
    from transformers import PreTrainedTokenizerFast

    def sampling(include):
        return SamplingParams(
            max_tokens=2,
            stop_token_ids=[3],
            include_stop_str_in_output=include,
            output_kind=kind,
        )

    async def run():
        core = make_engine(False)
        first, second = sampling(first_includes), sampling(not first_includes)
        proc, queue, inputs, send = await open_stream(core, first)
        tok = Tokenizer(
            models.WordLevel(
                {"P": 0, "Q": 1, "A": 2, "END": 3, "[UNK]": 4}, unk_token="[UNK]"
            )
        )
        tok.decoder = decoders.Fuse()
        proc.tokenizer = PreTrainedTokenizerFast(
            tokenizer_object=tok, unk_token="[UNK]"
        )
        task = queue._input_stream_task
        try:
            await send([0], first)
            if queued:
                await send([1], second)
            proc.process_outputs(
                complete(core.scheduler, core.scheduler.schedule(), [[3]])[0].outputs
            )
            if not queued:
                await send([1], second)
            inputs.put_nowait(None)
            await asyncio.wait_for(task, 2)
            proc.process_outputs(
                complete(core.scheduler, core.scheduler.schedule(), [[3]])[0].outputs
            )
            a, b = queue.get_nowait().outputs[0], queue.get_nowait().outputs[0]
            assert (a.text, a.stop_reason) == ("END" if first_includes else "", 3)
            assert b.stop_reason == 3
            if kind == RequestOutputKind.DELTA:
                assert b.text == ("" if first_includes else "END") and b.token_ids == [
                    3
                ]
            else:
                assert b.text == "END" and b.token_ids == [3, 3]
        finally:
            queue.close()
            await asyncio.gather(task, return_exceptions=True)

    asyncio.run(run())


def test_legacy_sampling_generator_follows_each_turns_effective_seed():
    from vllm.v1.worker.gpu_input_batch import CachedRequestState
    from vllm.v1.worker.gpu_model_runner import GPUModelRunner

    from vllm_iluvatar.v1.worker.streaming import install_prompt_score_update

    runner = object.__new__(GPUModelRunner)
    runner.device = torch.device("cpu")
    runner.input_batch = Mock()
    runner.late_interaction_runner = Mock()
    runner.uses_mrope = False
    runner.num_prompt_logprobs = {}
    state = CachedRequestState("s", [1], [], None, None, ([1],), 0, [])
    runner.requests = {"s": state}
    install_prompt_score_update(runner)

    def resume(seed, temperature=1):
        data = SimpleNamespace(
            prompt_token_ids=[1, 2],
            sampling_params=SamplingParams(seed=seed, temperature=temperature),
            prompt_embeds=None,
            mm_features=[],
            pooling_params=None,
            block_ids=([1],),
            num_computed_tokens=0,
        )
        return runner._update_streaming_request("s", data).generator

    for seed in (17, 23, -3):
        reference = torch.Generator().manual_seed(seed)
        g = resume(seed)
        assert g is not None
        torch.testing.assert_close(
            torch.rand(8, generator=g), torch.rand(8, generator=reference)
        )
        assert resume(seed) is g
        torch.testing.assert_close(
            torch.rand(8, generator=g), torch.rand(8, generator=reference)
        )
    assert resume(None) is None
    assert resume(23).initial_seed() == 23
    assert resume(23, temperature=0) is None


@pytest.mark.parametrize("queued", [False, True])
@pytest.mark.parametrize(
    ("first", "appended", "second", "expected"),
    [([0xE4], [65], [0xB8, 0xAD], "中"), ([65], [0xE4, 0xB8], [0xAD], "")],
)
def test_delta_text_decodes_generated_bytes_across_turns(
    queued, first, appended, second, expected
):
    from tokenizers import Tokenizer, decoders, models, pre_tokenizers
    from transformers import PreTrainedTokenizerFast

    symbols = pre_tokenizers.ByteLevel(add_prefix_space=False).pre_tokenize_str("中")[
        0
    ][0]
    vocab = dict(zip(symbols, "中".encode()))
    vocab.update({"P": 80, "A": 65, "[UNK]": 256})
    backend = Tokenizer(models.BPE(vocab, [], unk_token="[UNK]"))
    backend.decoder = decoders.ByteLevel()
    tokenizer = PreTrainedTokenizerFast(tokenizer_object=backend, unk_token="[UNK]")

    async def run():
        def sampling(count):
            return SamplingParams(
                max_tokens=count, ignore_eos=True, output_kind=RequestOutputKind.DELTA
            )

        a, b = sampling(len(first)), sampling(len(second))
        core = make_engine(False)
        proc, queue, inputs, send = await open_stream(core, a)
        proc.tokenizer = tokenizer
        producer = queue._input_stream_task

        def emit(token):
            sched = core.scheduler
            proc.process_outputs(
                complete(sched, sched.schedule(), [[token]])[0].outputs
            )
            return queue.get_nowait().outputs[0].text

        try:
            await send([80], a)
            if queued:
                await send(appended, b)
            for token in first:
                emit(token)
            if not queued:
                await send(appended, b)
            inputs.put_nowait(None)
            await asyncio.wait_for(producer, 3)
            assert "".join(emit(token) for token in second) == expected
        finally:
            queue.close()
            await asyncio.gather(producer, return_exceptions=True)

    asyncio.run(run())
