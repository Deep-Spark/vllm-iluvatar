# SPDX-License-Identifier: Apache-2.0
import json
from collections import deque
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch
from vllm.multimodal.inputs import MultiModalFeatureSpec, PlaceholderRange
from vllm.sampling_params import SamplingParams
from vllm.utils.hashing import get_hash_fn_by_name
from vllm.v1.core.kv_cache_manager import KVCacheManager
from vllm.v1.core.kv_cache_utils import get_request_block_hasher, init_none_hash
from vllm.v1.core.sched.async_scheduler import AsyncScheduler
from vllm.v1.core.sched.request_queue import FCFSRequestQueue
from vllm.v1.core.sched.scheduler import Scheduler
from vllm.v1.engine import EngineCoreRequest
from vllm.v1.engine.core import EngineCore
from vllm.v1.kv_cache_interface import KVCacheConfig, KVCacheGroupSpec, MLAAttentionSpec
from vllm.v1.outputs import ModelRunnerOutput
from vllm.v1.request import RequestStatus

from vllm_iluvatar.ilu_patch.general_patches.models.glm_moe_dsa import (
    patch_glm_mtp_prefix_cache,
)


def make_engine(
    model="glm_moe_dsa",
    method="mtp",
    hashing=True,
    algo="sha256",
    size=3,
    scheduler_cls=Scheduler,
    max_len=4096,
    kv_events=False,
):
    patch_glm_mtp_prefix_cache.register()
    engine = object.__new__(EngineCore)
    engine.vllm_config = SimpleNamespace(
        use_v2_model_runner=False,
        model_config=SimpleNamespace(hf_text_config=SimpleNamespace(model_type=model)),
        speculative_config=SimpleNamespace(method=method, num_speculative_tokens=3)
        if method
        else None,
        cache_config=SimpleNamespace(prefix_caching_hash_algo=algo),
    )
    scheduler = object.__new__(scheduler_cls)
    scheduler.hash_block_size = size
    scheduler.max_model_len = max_len
    scheduler.log_stats = False
    scheduler.defer_block_free = False
    scheduler.requests = {}
    scheduler.waiting = FCFSRequestQueue()
    scheduler.kv_holding_waiting = FCFSRequestQueue()
    scheduler.deferred_waiting = set()
    scheduler.num_waiting_for_streaming_input = 0
    scheduler.spec_decode_metrics_level = "none"
    scheduler.connector = None
    spec = MLAAttentionSpec(
        block_size=size,
        num_kv_heads=1,
        head_size=128,
        dtype=torch.bfloat16,
    )
    scheduler.kv_cache_manager = KVCacheManager(
        KVCacheConfig(
            max(256, max_len // size + 4), [], [KVCacheGroupSpec(["mtp.attn"], spec)]
        ),
        max_model_len=max_len,
        enable_kv_cache_events=kv_events,
        scheduler_block_size=size,
        hash_block_size=size,
        enable_caching=hashing,
        use_eagle=True,
        num_prefill_lookahead=1,
    )
    engine.scheduler = scheduler
    engine.mm_receiver_cache = None
    hash_fn = get_hash_fn_by_name(algo)
    init_none_hash(hash_fn)
    engine.request_block_hasher = (
        get_request_block_hasher(size, hash_fn) if hashing else None
    )
    return engine


def request(
    engine,
    tokens,
    *,
    mm_features=None,
    cache_salt=None,
    req_id="test",
    max_tokens=8,
    sampling=None,
    **kwargs,
):
    raw = EngineCoreRequest(
        request_id=req_id,
        prompt_token_ids=tokens,
        mm_features=mm_features,
        sampling_params=SamplingParams(
            max_tokens=max_tokens, ignore_eos=True, **(sampling or {})
        ),
        pooling_params=None,
        arrival_time=0.0,
        lora_request=None,
        cache_salt=cache_salt,
        data_parallel_rank=None,
        **kwargs,
    )
    return engine.preprocess_add_request(raw)[0]


@pytest.mark.parametrize("algo", ["sha256", "sha256_cbor"])
def test_mtp_pages_match_only_with_the_same_successor(algo):
    engine = make_engine(algo=algo)
    a = request(engine, [1, 2, 3, 4])
    assert a.block_hashes != request(engine, [1, 2, 3, 5]).block_hashes
    assert (
        a.block_hashes != request(engine, [1, 2, 3, 4], cache_salt="other").block_hashes
    )
    a.append_output_token_ids([5, 6, 7])
    assert a.block_hashes == request(engine, [1, 2, 3, 4, 5, 6, 7]).block_hashes
    assert len(a.block_hashes) == 2

    terminal = request(engine, [1, 2, 3])
    assert terminal.block_hashes == []
    terminal.append_output_token_ids([4, 5, 6, 7])
    assert terminal.block_hashes == a.block_hashes


@pytest.mark.parametrize("scheduler_cls", [Scheduler, AsyncScheduler])
def test_incremental_generation_publishes_same_pages_as_a_complete_prompt(
    scheduler_cls,
):
    engine = make_engine(size=64, scheduler_cls=scheduler_cls)
    scheduler = engine.scheduler
    manager = scheduler.kv_cache_manager
    producer = request(engine, list(range(63)), req_id="producer", max_tokens=194)
    producer.status = RequestStatus.RUNNING
    for start in range(63, 257, 4):
        outputs = list(range(start, min(start + 4, 257)))
        count = start + len(outputs) - 1 - producer.num_computed_tokens
        assert manager.allocate_slots(producer, count) is not None
        producer.num_computed_tokens += count
        if isinstance(scheduler, AsyncScheduler):
            producer.num_output_placeholders = len(outputs)
        scheduler._update_request_with_output(producer, outputs)
    assert producer.status == RequestStatus.FINISHED_LENGTH_CAPPED
    pages = manager.get_blocks("producer").get_block_ids()[0][:4]
    assert len(pages) == 4
    manager.free(producer)
    equivalent = request(engine, list(range(257)), req_id="equivalent")
    assert (
        len(producer.block_hashes) == 4
        and producer.block_hashes == equivalent.block_hashes
    )
    hits, n, _ = manager.get_computed_blocks(equivalent)
    assert n == 192 and hits.get_block_ids()[0] == pages[:3]
    different = list(range(257))
    different[64] = 41887
    fork = request(engine, different, req_id="fork")
    assert fork.block_hashes[0] != producer.block_hashes[0]
    assert manager.get_computed_blocks(fork)[1] == 0


@pytest.mark.parametrize("right", [13, 41887])
@pytest.mark.parametrize("queued", [True, False])
@pytest.mark.parametrize("scheduler_cls", [Scheduler, AsyncScheduler])
def test_streaming_stop_and_resume_reacquires_the_shifted_boundary(
    right, queued, scheduler_cls
):
    engine = make_engine(size=64, scheduler_cls=scheduler_cls)
    scheduler = engine.scheduler
    manager = scheduler.kv_cache_manager
    first = request(
        engine, list(range(64)), req_id="stream", max_tokens=1, resumable=True
    )
    update = request(engine, [right, 123], req_id="stream", resumable=True)
    scheduler.add_request(first)
    assert scheduler.waiting.pop_request() is first
    first.status = RequestStatus.RUNNING
    assert manager.allocate_slots(first, 64) is not None
    page = manager.get_blocks("stream").blocks[0][0]
    assert not first.block_hashes and page.block_hash is None
    if queued:
        scheduler.add_request(update)
    first.num_computed_tokens = 64
    if isinstance(scheduler, AsyncScheduler):
        first.num_output_placeholders = 1
    _, stopped = scheduler._update_request_with_output(first, [13])
    assert stopped and page.block_hash is not None
    old_hash = page.block_hash
    assert not scheduler._handle_stopped_request(first)
    if not queued:
        assert first.status == RequestStatus.WAITING_FOR_STREAMING_REQ
        scheduler.add_request(update)
    assert first.prompt_token_ids == list(range(64)) + [right, 123]
    keep = 64 if right == 13 else 0
    assert first.num_computed_tokens == keep
    assert page.ref_cnt == int(bool(keep)) and page.block_hash == old_hash
    cold = request(engine, list(first.prompt_token_ids), req_id="cold")
    assert first.block_hashes == cold.block_hashes
    assert manager.allocate_slots(first, first.num_tokens - keep) is not None
    assert (manager.get_blocks("stream").blocks[0][0] is page) == bool(keep)


def test_streaming_replay_respects_the_worker_free_fence():
    engine = make_engine(size=64)
    scheduler = engine.scheduler
    manager = scheduler.kv_cache_manager
    first = request(engine, list(range(64)), max_tokens=1, resumable=True)
    scheduler.add_request(first)
    scheduler.waiting.pop_request()
    first.status = RequestStatus.RUNNING
    manager.allocate_slots(first, 64)
    page = manager.get_blocks(first.request_id).blocks[0][0]
    first.num_computed_tokens = 64
    scheduler.add_request(request(engine, [41887, 123], resumable=True))
    assert scheduler._update_request_with_output(first, [13])[1]
    scheduler.defer_block_free = True
    scheduler.deferred_frees = deque()
    scheduler.processed_step_seq = 0
    scheduler.sched_step_seq = first.last_sched_seq = 1
    assert not scheduler._handle_stopped_request(first)
    assert not manager.get_blocks(first.request_id).blocks[0]
    scheduler._drain_deferred_frees()
    assert page.ref_cnt == 1
    scheduler.processed_step_seq = 1
    scheduler._drain_deferred_frees()
    assert page.ref_cnt == 0


def test_streaming_replay_preserves_another_requests_shared_pages():
    engine = make_engine(size=64)
    scheduler = engine.scheduler
    manager = scheduler.kv_cache_manager
    seed = request(engine, list(range(257)), req_id="seed")
    manager.allocate_slots(seed, seed.num_tokens)
    seed.num_computed_tokens = seed.num_tokens
    manager.cache_blocks(seed, seed.num_tokens)
    manager.free(seed)

    holder = request(engine, list(range(257)), req_id="holder")
    shared, count, _ = manager.get_computed_blocks(holder)
    assert count == 192
    manager.allocate_slots(holder, holder.num_tokens - count, count, shared)
    page = shared.blocks[0][0]
    original_hash = page.block_hash
    session = request(engine, list(range(193)), max_tokens=1, resumable=True)
    scheduler.add_request(session)
    scheduler.waiting.pop_request()
    shared, count, _ = manager.get_computed_blocks(session)
    assert count == 128 and shared.blocks[0][0] is page
    manager.allocate_slots(session, session.num_tokens - count, count, shared)
    assert page.ref_cnt == 2
    session.status = RequestStatus.RUNNING
    session.num_computed_tokens = session.num_tokens
    scheduler.add_request(request(engine, [41887, 123], resumable=True))
    assert scheduler._update_request_with_output(session, [13])[1]
    assert not scheduler._handle_stopped_request(session)
    assert session.num_computed_tokens == 192
    assert page.ref_cnt == 2 and page.block_hash == original_hash
    assert manager.get_blocks("holder").blocks[0][0] is page
    assert manager.get_blocks(session.request_id).blocks[0][0] is page
    assert manager.allocate_slots(session, session.num_tokens - 192) is not None
    assert page.ref_cnt == 2


def test_mmlu_pro_fork_reuses_the_page_with_the_matching_successor():
    # Exact GLM-5.3 token IDs from the three MMLU-Pro computer science prompts.
    fixture = Path(__file__).with_name("glm53_mmlu_pro_cs_prefixes.json")
    data = json.loads(fixture.read_text())
    engine = make_engine(size=64)
    manager = engine.scheduler.kv_cache_manager
    hits = []
    pages = []
    for index in ("55", "77", "177"):
        tokens = data["common_prefix"] + data[index]
        req = request(engine, tokens, req_id=index)
        cached, count, _ = manager.get_computed_blocks(req)
        hits.append(count)
        if index == "177":
            assert cached.blocks[0][20] is pages[1]
        assert manager.allocate_slots(req, len(tokens) - count, count, cached)
        pages.append(manager.get_blocks(index).blocks[0][20])
        req.num_computed_tokens = len(tokens)
        manager.cache_blocks(req, len(tokens))
        manager.free(req)
    assert hits == [0, 1216, 1344]
    assert pages[0] is not pages[1] and pages[2] is pages[1]


def test_known_hash_waits_for_worker_completion_before_publication():
    engine = make_engine(size=64)
    manager = engine.scheduler.kv_cache_manager
    req = request(engine, list(range(65)))
    assert manager.allocate_slots(req, 65) is not None
    block = manager.get_blocks("test").blocks[0][0]
    req.num_computed_tokens = 65
    req.num_in_flight_tokens = 65
    manager.cache_blocks(req, 65)
    assert len(req.block_hashes) == 1 and block.block_hash is None
    req.num_in_flight_tokens = 0
    manager.cache_blocks(req, 65)
    assert block.block_hash is not None


@pytest.mark.parametrize(
    ("model", "method", "hashing"),
    [
        ("glm_moe_dsa", None, True),
        ("glm_moe_dsa", "eagle", True),
        ("deepseek_v32", "mtp", True),
        ("glm_moe_dsa", "mtp", False),
    ],
)
def test_other_engines_keep_their_original_hasher(model, method, hashing):
    engine = make_engine(model, method, hashing)
    original = engine.request_block_hasher
    first = request(engine, [1, 2, 3, 4])
    second = request(engine, [1, 2, 3, 5])
    assert engine.request_block_hasher is original
    assert first.block_hashes == second.block_hashes
    assert len(first.block_hashes) == int(hashing)


def test_successor_embedding_and_multimodal_identity():
    engine = make_engine()
    tokens = [1, 2, 3, 0]
    embeds = torch.zeros(4, 2)
    changed = embeds.clone()
    changed[3] = 1
    assert (
        request(engine, tokens, prompt_embeds=embeds).block_hashes
        != request(engine, tokens, prompt_embeds=changed).block_hashes
    )

    def image(identifier):
        return MultiModalFeatureSpec(
            data=None,
            modality="image",
            identifier=identifier,
            mm_position=PlaceholderRange(offset=3, length=1),
        )

    assert (
        request(engine, tokens, mm_features=[image("a")]).block_hashes
        != request(engine, tokens, mm_features=[image("b")]).block_hashes
    )


@pytest.mark.parametrize("position", [1, 3])
def test_mixed_prompt_distinguishes_token_zero_from_embedding(position):
    engine = make_engine()
    embeds = torch.zeros(5, 2)
    mask = [True, True, True, True, False]
    changed = mask.copy()
    changed[position] = False
    assert (
        request(
            engine, [0] * 5, prompt_embeds=embeds, prompt_is_token_ids=mask
        ).block_hashes
        != request(
            engine, [0] * 5, prompt_embeds=embeds, prompt_is_token_ids=changed
        ).block_hashes
    )


@pytest.mark.parametrize("caching", [True, False])
@pytest.mark.parametrize("right, work", [(13, 2), (41887, 66)])
def test_40k_session_retains_completed_pages(caching, right, work):
    size, n = 64, 40960
    engine = make_engine(size=size, hashing=caching, max_len=n + 64)
    sched = engine.scheduler
    manager = sched.kv_cache_manager
    first = request(engine, list(range(n)), max_tokens=1, resumable=True)
    sched.add_request(first)
    sched.waiting.pop_request()
    first.status = RequestStatus.RUNNING
    assert manager.allocate_slots(first, n) is not None
    pages = list(manager.get_blocks(first.request_id).blocks[0])
    first.num_computed_tokens = n
    sched.add_request(request(engine, [right, 123], resumable=True))
    assert sched._update_request_with_output(first, [13])[1]
    assert not sched._handle_stopped_request(first)
    assert first.num_tokens - first.num_computed_tokens == work
    assert pages[-1].ref_cnt == int(right == 13)
    assert len(manager.get_blocks(first.request_id).blocks[0]) == n // size - int(
        right != 13
    )
    assert manager.allocate_slots(first, work) is not None
    actual = manager.get_blocks(first.request_id).blocks[0]
    assert all(a is b for a, b in zip(actual, pages[:-1]))
    if right == 13:
        assert actual[n // size - 1] is pages[-1]


@pytest.mark.parametrize(
    "previous,next_params,skip",
    [
        ({}, {"prompt_logprob_token_ids": [13]}, True),
        ({}, {"prompt_logprobs": 1}, True),
        ({}, {"skip_reading_prefix_cache": True}, True),
        ({"skip_reading_prefix_cache": True}, {}, False),
    ],
)
def test_resume_uses_new_prompt_score_policy(previous, next_params, skip):
    engine = make_engine(size=64, max_len=4500)
    sched = engine.scheduler
    manager = sched.kv_cache_manager
    first = request(
        engine, list(range(4096)), max_tokens=1, resumable=True, sampling=previous
    )
    sched.add_request(first)
    sched.waiting.pop_request()
    first.status = RequestStatus.RUNNING
    manager.allocate_slots(first, 4096)
    first.num_computed_tokens = 4096
    sched.add_request(
        request(engine, [41887, 123], resumable=True, sampling=next_params)
    )
    assert sched._update_request_with_output(first, [13])[1]
    assert not sched._handle_stopped_request(first)
    assert first.skip_reading_prefix_cache is skip
    assert manager.get_computed_blocks(first)[1] == (0 if skip else 3968)
    assert first.num_computed_tokens == (0 if skip else 4032)


@pytest.mark.parametrize("scheduler_cls", [Scheduler, AsyncScheduler])
@pytest.mark.parametrize("stale", [False, True])
def test_empty_worker_completion_publishes_before_the_next_allocation(
    scheduler_cls, stale
):
    engine = make_engine(size=64, max_len=8192, scheduler_cls=scheduler_cls)
    sched = engine.scheduler
    manager = sched.kv_cache_manager
    req = request(engine, list(range(4097)), req_id="first")
    peer = request(engine, list(range(4097)), req_id="second")
    sched.requests[req.request_id] = req
    sched.running = [req]
    sched.aux_output_connector = sched.ec_connector = sched.perf_metrics = None
    sched.encoder_cache_mismatch_reqs = set()
    sched.grammar_compile_error_reqs = set()
    sched.finished_req_ids_dict = None
    sched.is_mm_encoder_only = sched.return_sampling_mask = False
    sched.make_stats = Mock(return_value=None)
    sched.encoder_cache_manager = Mock()
    sched._inflight_prefills = {req}
    sched.reset_preempted_req_ids = set()
    req.status = RequestStatus.RUNNING
    manager.allocate_slots(req, 1024)
    req.num_computed_tokens = req.num_in_flight_tokens = 1024
    assert manager.get_computed_blocks(peer)[1] == 0
    if stale:
        sched._preempt_request(req, 0, drop_stale_output=True)
    result = ModelRunnerOutput(
        req_ids=["first"], req_id_to_index={"first": 0}, sampled_token_ids=[[]]
    )
    result._ilu_draft_kv_written = True
    step = SimpleNamespace(
        num_scheduled_tokens={"first": 1024},
        scheduled_spec_decode_tokens={},
        total_num_scheduled_tokens=1024,
    )
    sched.update_from_output(step, result)
    assert req.num_in_flight_tokens == 0
    assert manager.get_computed_blocks(peer)[1] == (0 if stale else 960)


@pytest.mark.parametrize("salt", [None, "tenant"])
@pytest.mark.parametrize("media", [False, True])
def test_kv_event_wire_hash_distinguishes_two_successors(salt, media):
    import msgspec
    from vllm.distributed.kv_events import BlockStored, KVEventBatch
    from vllm.v1.core.kv_cache_utils import hash_block_tokens, maybe_convert_block_hash

    engine = make_engine(size=64, kv_events=True)
    manager = engine.scheduler.kv_cache_manager
    events = []
    for i, right in enumerate((64, 400)):
        features = (
            [
                MultiModalFeatureSpec(
                    data=None,
                    modality="image",
                    identifier="image",
                    mm_position=PlaceholderRange(offset=63, length=2),
                )
            ]
            if media
            else None
        )
        req = request(
            engine,
            [*range(64), right],
            req_id=str(i),
            mm_features=features,
            cache_salt=salt,
        )
        manager.allocate_slots(req, 65)
        req.num_computed_tokens = 65
        manager.cache_blocks(req, 65)
        manager.free(req)
        events.extend(manager.take_events())
    batch = KVEventBatch(ts=0.0, events=events)
    received = msgspec.msgpack.decode(msgspec.msgpack.encode(batch), type=KVEventBatch)
    stored = [event for event in received.events if isinstance(event, BlockStored)]
    assert len(stored) == 2
    assert stored[0].token_ids == stored[1].token_ids
    assert stored[0].block_hashes != stored[1].block_hashes
    for event in stored:
        rebuilt = hash_block_tokens(
            get_hash_fn_by_name("sha256"), None, event.token_ids, event.extra_keys[0]
        )
        assert maybe_convert_block_hash(rebuilt) == event.block_hashes[0]


def test_changed_successor_detaches_a_tail_still_held_by_a_reader():
    engine = make_engine(size=64)
    sched, manager = engine.scheduler, engine.scheduler.kv_cache_manager
    ids = list(range(128))
    session = request(engine, ids.copy(), req_id="stream", max_tokens=1, resumable=True)
    sched.add_request(session)
    sched.waiting.pop_request()
    session.status = RequestStatus.RUNNING
    manager.allocate_slots(session, 128)
    session.num_computed_tokens = 128
    assert sched._update_request_with_output(session, [13])[1]
    assert not sched._handle_stopped_request(session)
    tail = manager.get_blocks("stream").blocks[0][1]
    stored = tail.block_hash
    longer = request(engine, ids + [13] + list(range(129, 257)), req_id="longer")
    hits, n, _ = manager.get_computed_blocks(longer)
    manager.allocate_slots(longer, longer.num_tokens - n, n, hits)
    longer.num_computed_tokens = longer.num_tokens
    manager.cache_blocks(longer, longer.num_tokens)
    manager.free(longer)
    reader = request(engine, list(longer.all_token_ids), req_id="reader")
    hits, n, _ = manager.get_computed_blocks(reader)
    assert n == 192 and hits.blocks[0][1] is tail
    manager.allocate_slots(reader, reader.num_tokens - n, n, hits)
    assert tail.ref_cnt == 2
    sched.add_request(request(engine, [41887, 123], req_id="stream", resumable=True))
    assert session.num_computed_tokens == 64
    assert tail.ref_cnt == 1 and tail.block_hash == stored
    manager.allocate_slots(session, 66)
    assert manager.get_blocks("stream").blocks[0][1] is not tail
    assert manager.get_blocks("reader").blocks[0][1] is tail
    assert tail.ref_cnt == 1 and tail.block_hash == stored


@pytest.mark.parametrize("queued", [False, True])
def test_new_prompt_score_settings_apply_to_the_correct_stream_turn(queued):
    from vllm.v1.engine.detokenizer import IncrementalDetokenizer
    from vllm.v1.engine.logprobs import LogprobsProcessor
    from vllm.v1.engine.output_processor import OutputProcessor, RequestState

    from vllm_iluvatar.v1.engine.output_processor import (
        make_update_streaming_request_state,
    )

    patch_glm_mtp_prefix_cache.register()
    state = object.__new__(RequestState)
    state.prompt = None
    state.prompt_token_ids = [1]
    state.queue = None
    state.detokenizer = IncrementalDetokenizer()
    state.stats = None
    state.input_chunk_queue = deque() if queued else None
    old = SimpleNamespace(sampling_params=SamplingParams())
    scores = LogprobsProcessor.from_new_request(None, old)
    state.logprobs_processor = scores
    proc = object.__new__(OutputProcessor)
    receive = make_update_streaming_request_state(proc._update_streaming_request_state)

    def new(k, token):
        return SimpleNamespace(
            resumable=True,
            prompt_token_ids=[token],
            arrival_time=0.0,
            sampling_params=SamplingParams(prompt_logprobs=k),
        )

    receive(state, new(1, 2), None)
    if queued:
        receive(state, new(None, 3), None)
        assert scores.num_prompt_logprobs is None
        state.apply_streaming_update(state.input_chunk_queue.popleft())
    assert scores.num_prompt_logprobs == 1 and scores.prompt_logprobs == [None]
    if queued:
        state.apply_streaming_update(state.input_chunk_queue.popleft())
        assert scores.num_prompt_logprobs is None and scores.prompt_logprobs is None


@pytest.mark.parametrize("scheduler_cls", [Scheduler, AsyncScheduler])
def test_single_token_decode_only_calls_native_cache_when_a_page_advances(
    scheduler_cls,
):
    engine = make_engine(size=64, scheduler_cls=scheduler_cls)
    sched = engine.scheduler
    manager = sched.kv_cache_manager
    coordinator = manager.coordinator
    native = Mock(wraps=coordinator.cache_blocks)
    coordinator.cache_blocks = native
    req = request(engine, list(range(64)), max_tokens=1600)
    req.status = RequestStatus.RUNNING
    manager.allocate_slots(req, 64)
    req.num_computed_tokens = 64
    if scheduler_cls is AsyncScheduler:
        req.num_output_placeholders = 1
    sched._update_request_with_output(req, [13])
    native.reset_mock()
    for i in range(1024):
        assert manager.allocate_slots(req, 1) is not None
        req.num_computed_tokens += 1
        if scheduler_cls is AsyncScheduler:
            req.num_output_placeholders = 1
        sched._update_request_with_output(req, [i])
    assert native.call_count == 16
    assert coordinator.single_type_managers[0].num_cached_block[req.request_id] == 17


@pytest.mark.parametrize("explicit_read", [False, True])
def test_fixed_token_score_start_never_skips_a_scored_position(explicit_read):
    engine = make_engine(size=64)
    sched = engine.scheduler
    manager = sched.kv_cache_manager
    session = request(engine, list(range(257)), max_tokens=1, resumable=True)
    sched.add_request(session)
    sched.waiting.pop_request()
    session.status = RequestStatus.RUNNING
    manager.allocate_slots(session, 257)
    session.num_computed_tokens = 257
    opts = {"prompt_logprob_token_ids": [13], "prompt_logprob_start": 101}
    if explicit_read:
        opts["skip_reading_prefix_cache"] = False
    sched.add_request(request(engine, [13, 123], resumable=True, sampling=opts))
    assert sched._update_request_with_output(session, [13])[1]
    assert not sched._handle_stopped_request(session)
    assert 0 < session.num_computed_tokens <= 101
    assert session.skip_reading_prefix_cache is (not explicit_read)
