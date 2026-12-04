# SPDX-License-Identifier: Apache-2.0
"""Pinned GLM scheduler fixtures and backend KV recovery checks."""

from unittest.mock import MagicMock

import pytest
import torch
from vllm.config import CacheConfig, DeviceConfig, SchedulerConfig, VllmConfig
from vllm.sampling_params import RequestOutputKind, SamplingParams
from vllm.utils.hashing import get_hash_fn_by_name
from vllm.v1.core.kv_cache_utils import get_request_block_hasher, init_none_hash
from vllm.v1.core.sched.async_scheduler import AsyncScheduler
from vllm.v1.core.sched.scheduler import Scheduler
from vllm.v1.engine import EngineCoreRequest, FinishReason
from vllm.v1.engine.core import EngineCore
from vllm.v1.kv_cache_interface import KVCacheConfig, KVCacheGroupSpec, MLAAttentionSpec
from vllm.v1.outputs import KVConnectorOutput, ModelRunnerOutput
from vllm.v1.structured_output import StructuredOutputManager

from vllm_iluvatar.ilu_patch.general_patches import patch_glm_mtp_prefix_cache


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
