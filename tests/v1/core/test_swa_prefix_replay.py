# SPDX-License-Identifier: Apache-2.0
"""Native allocator regression for a transient, longer SWA prefix hit."""

import inspect
from types import SimpleNamespace as NS

import pytest
import torch
from vllm.v1.core.kv_cache_coordinator import KVCacheCoordinator
from vllm.v1.core.kv_cache_manager import KVCacheManager
from vllm.v1.kv_cache_interface import (
    CircularBufferSpec,
    FullAttentionSpec,
    KVCacheConfig,
    KVCacheGroupSpec,
    MLAAttentionSpec,
    SlidingWindowSpec,
)
from vllm.v1.request import RequestStatus

from vllm_iluvatar.v1.core.ilu_swa_prefix_replay import wrap_replay_boundaries


def _swa(block=32):
    return SlidingWindowSpec(
        block_size=block,
        num_kv_heads=2,
        head_size=192,
        head_size_v=192,
        dtype=torch.uint8,
        sliding_window=512,
        extra_retained_tokens=2,
    )


@pytest.mark.parametrize(
    "prompt,reprefill,expected",
    [
        (262155, 2, (261888,)),
        (262144, 2, (261888,)),
        (261888, 2, (261120,)),
        (261889, 2, (261120,)),
        (261921, 2, (261120, 261888)),
        (261922, 2, (261888,)),
        (0, 2, (0,)),
        (1, 2, (0,)),
    ],
)
def test_swa_retains_actual_reachable_boundary(prompt, reprefill, expected):
    coordinator = NS(
        eagle_group_ids={0},
        scheduler_block_size=768,
        num_reprefillable_tokens=reprefill,
        single_type_managers=[NS(kv_cache_spec=_swa(), block_size=32)],
    )
    method = wrap_replay_boundaries(lambda *_: pytest.fail("unexpected fallback"))
    assert method(coordinator, NS(num_prompt_tokens=prompt)) == expected


@pytest.mark.parametrize(
    "prompt,reprefill,expected",
    [
        (32, 0, (0, 16)),
        (33, 0, (16,)),
        (31, 0, (0,)),
        (32, 2, (0, 16)),
        (33, 2, (0, 16)),
        (64, 2, (32, 48)),
        (65, 2, (32, 48)),
    ],
)
def test_resend_and_extension_retain_prefill_and_future_hits(
    prompt,
    reprefill,
    expected,
):
    coordinator = NS(
        eagle_group_ids={0},
        scheduler_block_size=16,
        num_reprefillable_tokens=reprefill,
        single_type_managers=[NS(kv_cache_spec=_swa(16), block_size=16)],
    )
    assert (
        wrap_replay_boundaries(lambda *_: ())(coordinator, NS(num_prompt_tokens=prompt))
        == expected
    )


@pytest.mark.parametrize("kind", ["no_eagle", "other_spec", "dcp", "pcp"])
def test_other_cache_policies_keep_native_behavior(kind):
    coordinator = NS(
        eagle_group_ids=set() if kind == "no_eagle" else {0},
        single_type_managers=[
            NS(kv_cache_spec=object() if kind == "other_spec" else _swa())
        ],
        dcp_world_size=2 if kind == "dcp" else 1,
        pcp_world_size=2 if kind == "pcp" else 1,
    )
    request = NS(num_prompt_tokens=33)
    calls = []

    def original(c, r):
        calls.append((c, r))
        return (123, 456)

    assert wrap_replay_boundaries(original)(coordinator, request) == (123, 456)
    assert calls == [(coordinator, request)]


def _config():
    specs = [_swa() for _ in range(4)] + [
        FullAttentionSpec(
            block_size=16,
            num_kv_heads=2,
            head_size=192,
            head_size_v=192,
            dtype=torch.uint8,
            page_size_padded=24576,
        ),
        CircularBufferSpec(
            block_size=16,
            num_kv_heads=1,
            head_size=512,
            head_size_v=0,
            dtype=torch.bfloat16,
            page_size_padded=24576,
        ),
        MLAAttentionSpec(
            block_size=768,
            num_kv_heads=1,
            head_size=256,
            dtype=torch.uint8,
            tokens_per_state=8,
            alignment=None,
        ),
    ]
    return KVCacheConfig(
        num_blocks=30227,
        kv_cache_tensors=[],
        prefix_cache_retention_interval=0,
        kv_cache_groups=[
            KVCacheGroupSpec(
                layer_names=[f"group{i}"],
                kv_cache_spec=spec,
                is_eagle_group=i < 4,
            )
            for i, spec in enumerate(specs)
        ],
    )


def _request(number, prompt, output):
    return NS(
        request_id=str(number),
        num_tokens=prompt,
        num_prompt_tokens=prompt,
        num_computed_tokens=0,
        num_in_flight_tokens=0,
        block_hashes=[
            (i + 1).to_bytes(32, "little") for i in range((prompt + output + 15) // 16)
        ],
        skip_reading_prefix_cache=False,
        status=RequestStatus.WAITING,
        shared_prefix_boundary=0,
        mm_features=[],
        lora_request=None,
        cache_salt=None,
    )


def _small_config(hybrid):
    groups = [
        KVCacheGroupSpec(
            layer_names=["swa"],
            kv_cache_spec=_swa(16),
            is_eagle_group=True,
        )
    ]
    if hybrid:
        groups.append(
            KVCacheGroupSpec(
                layer_names=["full"],
                kv_cache_spec=FullAttentionSpec(
                    block_size=16,
                    num_kv_heads=2,
                    head_size=192,
                    head_size_v=192,
                    dtype=torch.uint8,
                ),
            )
        )
    return KVCacheConfig(
        num_blocks=256,
        kv_cache_tensors=[],
        prefix_cache_retention_interval=0,
        kv_cache_groups=groups,
    )


def _hit(cache, prompt):
    _, hit, _ = cache.get_computed_blocks(_request("sibling", prompt, 64))
    return hit


@pytest.mark.parametrize("hybrid", [False, True])
@pytest.mark.parametrize(
    "prompt,extension,prefill_hit,decode_hit",
    [
        (32, 0, 0, 0),
        (32, 1, 0, 16),
        (33, 0, 0, 16),
        (33, 1, 0, 16),
        (64, 0, 32, 32),
        (64, 1, 32, 48),
        (65, 0, 32, 48),
        (65, 1, 32, 48),
    ],
)
def test_decode_publishes_finalized_prompt_tail_for_later_reuse(
    monkeypatch, hybrid, prompt, extension, prefill_hit, decode_hit
):
    monkeypatch.setattr(
        KVCacheCoordinator,
        "get_replay_boundaries",
        wrap_replay_boundaries(
            inspect.unwrap(KVCacheCoordinator.get_replay_boundaries)
        ),
    )
    cache = KVCacheManager(
        _small_config(hybrid),
        256,
        16,
        16,
        max_in_flight_tokens=16,
        use_eagle=True,
        num_prefill_lookahead=3,
    )
    source = _request("source", prompt, 64)
    assert cache.allocate_slots(source, prompt) is not None
    source.num_computed_tokens = prompt
    source.status = RequestStatus.RUNNING
    # Merely retaining a future boundary must not publish its unfinalized KV.
    assert _hit(cache, prompt + extension) == prefill_hit
    for generated in (4, 8):
        source.num_tokens = prompt + generated
        assert cache.allocate_slots(source, 4, num_lookahead_tokens=3) is not None
        source.num_computed_tokens += 4
        assert _hit(cache, prompt + extension) == decode_hit
    cache.free(source)
    assert _hit(cache, prompt + extension) == decode_hit


@pytest.mark.parametrize(
    "prompt,prefill_hit,decode_hit",
    [(261921, 261120, 261888), (262155, 261888, 261888)],
)
def test_hybrid_prefill_checkpoint_survives_until_decode_tail_finalizes(
    monkeypatch, prompt, prefill_hit, decode_hit
):
    monkeypatch.setattr(
        KVCacheCoordinator,
        "get_replay_boundaries",
        wrap_replay_boundaries(
            inspect.unwrap(KVCacheCoordinator.get_replay_boundaries)
        ),
    )
    cache = KVCacheManager(
        _config(),
        270400,
        768,
        16,
        max_in_flight_tokens=256,
        use_eagle=True,
        num_prefill_lookahead=3,
    )
    source = _request("source", prompt, 64)
    for begin in range(0, prompt, 256):
        take = min(256, prompt - begin)
        assert cache.allocate_slots(source, take) is not None
        source.num_computed_tokens += take
    source.status = RequestStatus.RUNNING
    assert _hit(cache, prompt) == prefill_hit
    source.num_tokens += 4
    assert cache.allocate_slots(source, 4, num_lookahead_tokens=3) is not None
    source.num_computed_tokens += 4
    assert _hit(cache, prompt) == decode_hit
    cache.free(source)
    assert _hit(cache, prompt) == decode_hit


@pytest.mark.parametrize("fixed,expected_completed", [(False, 32), (True, 48)])
def test_promoted_shared_prefix_survives_next_batches(
    monkeypatch,
    fixed,
    expected_completed,
):
    # Preserve the native lookup/allocation/eviction implementations. The only
    # changed method computes which SWA checkpoints remain reusable.
    native = inspect.unwrap(KVCacheCoordinator.get_replay_boundaries)
    monkeypatch.setattr(
        KVCacheCoordinator,
        "get_replay_boundaries",
        wrap_replay_boundaries(native) if fixed else native,
    )
    cache = KVCacheManager(
        _config(),
        270400,
        768,
        16,
        max_in_flight_tokens=256,
        use_eagle=True,
        num_prefill_lookahead=3,
    )
    prompt, output = 262155, 8192
    warm = _request(0, prompt, output)
    for begin in range(0, prompt, 256):
        take = min(256, prompt - begin)
        assert cache.allocate_slots(warm, take) is not None
        warm.num_computed_tokens += take
    completed = 0
    for batch in range(3):
        active = [warm] if batch == 0 else []
        warm.status = RequestStatus.RUNNING
        for j in range(16 - len(active)):
            request = _request(1 + batch * 16 + j, prompt, output)
            blocks, hit, junction = cache.get_computed_blocks(request)
            if hit == 0:
                assert not fixed and request.request_id == "33"
                assert completed == expected_completed
                return
            request.shared_prefix_boundary = junction
            take = min(256, prompt - hit)
            assert (
                cache.allocate_slots(
                    request,
                    take,
                    num_new_computed_tokens=hit,
                    new_computed_blocks=blocks,
                )
                is not None
            )
            request.num_computed_tokens = hit + take
            while request.num_computed_tokens < prompt:
                take = min(256, prompt - request.num_computed_tokens)
                assert cache.allocate_slots(request, take) is not None
                request.num_computed_tokens += take
            request.status = RequestStatus.RUNNING
            active.append(request)
        for generated in range(0, output, 4):
            for request in active:
                request.num_tokens = prompt + generated + 4
                assert (
                    cache.allocate_slots(request, 4, num_lookahead_tokens=3) is not None
                )
                request.num_computed_tokens += 4
        for request in active:
            cache.free(request)
        completed += 16
    assert fixed and completed == expected_completed
