# SPDX-License-Identifier: Apache-2.0
"""Producer APC must survive the bounded PD replay tail without eviction."""

import pytest
import torch
from vllm.sampling_params import SamplingParams
from vllm.utils.hashing import sha256
from vllm.v1.core.kv_cache_utils import get_request_block_hasher, init_none_hash
from vllm.v1.kv_cache_interface import (
    CircularBufferSpec,
    FullAttentionSpec,
    KVCacheConfig,
    KVCacheGroupSpec,
    KVQuantMode,
    MLAAttentionSpec,
    SlidingWindowSpec,
)
from vllm.v1.request import Request

from vllm_iluvatar.ilu_patch.general_patches import patch_kv_cache_policy
from vllm_iluvatar.models.step5.ilu_pd.cache import IluStep5ProducerCacheManager
from vllm_iluvatar.models.step5.ilu_pd.geometry import normalize_specs
from vllm_iluvatar.models.step5.ilu_pd.policy import (
    ALIGNMENT,
    PRODUCER_REPLAY,
    PRODUCER_RETAINED,
)


@pytest.fixture(scope="module", autouse=True)
def cache_policies():
    patch_kv_cache_policy.register()


def request(name, tokens, offset=0, remote=True):
    init_none_hash(sha256)
    r = Request(
        request_id=name,
        prompt_token_ids=list(range(offset, offset + tokens)),
        sampling_params=SamplingParams(max_tokens=1),
        pooling_params=None,
        block_hasher=get_request_block_hasher(16, sha256),
    )
    if remote:
        r.kv_transfer_params = {"do_remote_decode": True}
    return r


def manager(retention=0):
    attention = dict(
        block_size=16,
        num_kv_heads=1,
        head_size=192,
        dtype=torch.uint8,
        kv_quant_mode=KVQuantMode.FP8_PER_TENSOR,
    )
    specs = normalize_specs(
        {
            "full": FullAttentionSpec(**attention),
            "swa": SlidingWindowSpec(**attention, sliding_window=512),
            "ring": CircularBufferSpec(
                block_size=16,
                num_kv_heads=1,
                head_size=512,
                head_size_v=0,
                dtype=torch.bfloat16,
            ),
            "summary": MLAAttentionSpec(
                block_size=16,
                num_kv_heads=1,
                head_size=256,
                dtype=torch.uint8,
                tokens_per_state=8,
                alignment=512,
            ),
        },
        extra_retained_tokens=PRODUCER_RETAINED,
    )
    config = KVCacheConfig(
        num_blocks=32768,
        kv_cache_tensors=[],
        kv_cache_groups=[
            KVCacheGroupSpec([name], spec) for name, spec in specs.items()
        ],
        prefix_cache_retention_interval=retention,
    )
    return IluStep5ProducerCacheManager(
        config,
        max_model_len=270400,
        scheduler_block_size=ALIGNMENT,
        hash_block_size=16,
        max_in_flight_tokens=2048,
    )


def prefill(m, r, stop=None):
    end = r.num_prompt_tokens if stop is None else stop
    while r.num_computed_tokens < end:
        count = min(1536, end - r.num_computed_tokens)
        m.remove_skipped_blocks(
            r.request_id, r.num_computed_tokens, r.num_prompt_tokens
        )
        assert m.allocate_slots(r, num_new_tokens=count) is not None
        r.num_computed_tokens += count
        m.cache_blocks(r, r.num_computed_tokens)


@pytest.mark.parametrize("tokens", [99841, 100000, 100080, 100609, 261121, 262144])
@pytest.mark.parametrize("extension", [0, 512, 2048, 4096])
@pytest.mark.parametrize("retention", [0, None])
def test_long_prefix_reused_without_capacity_pressure(tokens, extension, retention):
    m = manager(retention)
    original = request("original", tokens)
    prefill(m, original)
    m.free(original)
    assert m.block_pool.get_num_free_blocks() == 32767
    probe = request("probe", tokens + extension)
    expected = min(tokens, tokens + extension - 1 - PRODUCER_REPLAY)
    expected = expected // ALIGNMENT * ALIGNMENT
    assert m.get_computed_blocks(probe)[1] == expected


def test_producer_does_not_publish_uncomputed_tail_or_match_unrelated_input():
    m = manager()
    original = request("original", 100000)
    prefill(m, original, stop=49152)
    assert m.get_computed_blocks(request("unfinished", 100000))[1] == 0
    prefill(m, original)
    m.free(original)
    assert m.get_computed_blocks(request("different", 100000, offset=1))[1] == 0


def test_producer_retains_replay_guard_and_non_remote_lookup_contract():
    m = manager()
    remote = request("remote", 100000)
    ordinary = request("ordinary", 100000, remote=False)
    assert m.get_max_cache_hit_length(remote) == 100000 - 1 - PRODUCER_REPLAY
    assert m.get_max_cache_hit_length(ordinary) == 99999
    assert m.coordinator.get_replay_boundaries(ordinary) == (99999,)


@pytest.mark.parametrize("retention", [1536, 3072])
def test_periodic_checkpoint_reuses_an_earlier_agentic_fork(retention):
    m = manager(retention)
    original = request("original", 100000)
    prefill(m, original)
    m.free(original)
    fork = Request(
        request_id="fork",
        prompt_token_ids=list(range(95000)) + list(range(1000000, 1005000)),
        sampling_params=SamplingParams(max_tokens=1),
        pooling_params=None,
        block_hasher=get_request_block_hasher(16, sha256),
    )
    fork.kv_transfer_params = {"do_remote_decode": True}
    hit = m.get_computed_blocks(fork)[1]
    assert 90000 <= hit <= 95000
