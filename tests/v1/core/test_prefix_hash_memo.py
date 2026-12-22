# SPDX-License-Identifier: Apache-2.0

from types import SimpleNamespace

import pytest
from vllm import SamplingParams
from vllm.utils.hashing import get_hash_fn_by_name
from vllm.v1.core import kv_cache_utils as cache
from vllm.v1.request import Request

from vllm_iluvatar.models.deepseek_v41.perf.ivcore30.runtime.prefix_hash_memo import (
    memoize_plain_prefix,
)


def request(tokens, **options):
    return Request("r", tokens, SamplingParams(max_tokens=1), None, **options)


def test_memo_computes_exact_stock_hashes_and_leaves_requests_intact(monkeypatch):
    monkeypatch.setattr(cache, "NONE_HASH", b"first", raising=False)
    compute = cache.get_request_block_hasher(128, get_hash_fn_by_name("sha256"))
    calls = []

    def counted(req):
        calls.append(len(req.block_hashes))
        return compute(req)

    memo = memoize_plain_prefix(128, counted)
    tokens = list(range(6144))
    for changed in (tokens, tokens, tokens, tokens[:4100] + [42] + tokens[4101:]):
        req = request(changed)
        assert memo(req) == compute(req)
        assert req.block_hashes == []
    assert calls == [0, 16, 48, 32]
    monkeypatch.setattr(cache, "NONE_HASH", b"second")
    req = request(tokens)
    assert memo(req) == compute(req)
    assert calls[-1] == 0
    req.block_hashes.extend(compute(req)[:4])
    assert memo(req) == compute(req)
    assert calls[-1] == 4


@pytest.mark.parametrize("kind", ["salt", "embeds", "mm", "lora", "skip", "short"])
def test_contextual_requests_keep_the_stock_path(kind):
    req = request([2] * (512 if kind == "short" else 4096))
    if kind == "salt":
        req.cache_salt = "tenant"
    elif kind == "mm":
        req.mm_features = [object()]
    elif kind == "embeds":
        req.prompt_embeds = object()
    elif kind == "lora":
        req.lora_request = object()
    elif kind == "skip":
        req.sampling_params.skip_reading_prefix_cache = True
    calls = []
    memo = memoize_plain_prefix(128, lambda r: calls.append(r) or [])
    assert memo(req) == memo(req) == []
    assert calls == [req, req]


@pytest.mark.parametrize("eligible", [False, True])
def test_plugin_loaded_during_engine_construction(monkeypatch, eligible):
    from vllm.v1.engine.core import EngineCore

    from vllm_iluvatar.ilu_patch import general_patch
    from vllm_iluvatar.ilu_patch.general_patches.engine import patch_request_setup
    from vllm_iluvatar.ilu_patch.general_patches.models.deepseek_v41 import (
        patch_prefix_hash_memo as patch,
    )
    from vllm_iluvatar.models.deepseek_v41.perf.ivcore30 import policy

    monkeypatch.setattr(cache, "NONE_HASH", b"root", raising=False)
    monkeypatch.setattr(patch.envs, "VLLM_ILU_V41_PREFIX_HASH_MEMO", True)
    monkeypatch.setattr(patch_request_setup, "_setups", {})
    monkeypatch.setattr(general_patch, "_APPLIED", set())
    monkeypatch.setattr(policy, "is_tg300_dp8_offload_producer", lambda _: eligible)
    hash_calls = []

    def digest(obj):
        hash_calls.append(None)
        return get_hash_fn_by_name("sha256")(obj)

    def initialize(engine):
        # Mirrors EngineCore: general plugins load before the hasher is constructed.
        patch.register()
        engine.vllm_config = object()
        engine.scheduler = SimpleNamespace()  # Custom scheduler exposes no block size.
        engine.request_block_hasher = cache.get_request_block_hasher(128, digest)

    def prepare(engine, tokens):
        return engine.request_block_hasher(request(tokens))

    monkeypatch.setattr(EngineCore, "__init__", initialize)
    monkeypatch.setattr(EngineCore, "preprocess_add_request", prepare)
    monkeypatch.setattr(EngineCore, "reset_prefix_cache", lambda _, ok: ok)
    first, second = EngineCore(), EngineCore()
    tokens = list(range(4096))
    expected = first.preprocess_add_request(tokens)
    hash_calls.clear()
    assert first.preprocess_add_request(tokens) == expected
    assert len(hash_calls) == (16 if eligible else 32)
    hash_calls.clear()
    assert second.preprocess_add_request(tokens) == expected
    assert len(hash_calls) == 32
    assert not first.reset_prefix_cache(False)
    hash_calls.clear()
    assert first.preprocess_add_request(tokens) == expected
    assert len(hash_calls) == (0 if eligible else 32)
    assert first.reset_prefix_cache(True)
    hash_calls.clear()
    assert first.preprocess_add_request(tokens) == expected
    assert len(hash_calls) == 32


def test_successful_reset_discards_inflight_memo_write(monkeypatch):
    monkeypatch.setattr(cache, "NONE_HASH", b"root", raising=False)
    stock = cache.get_request_block_hasher(128, get_hash_fn_by_name("sha256"))
    starting_blocks = []

    def reset_during_compute(req):
        starting_blocks.append(len(req.block_hashes))
        if len(starting_blocks) == 1:
            memo.clear()
        return stock(req)

    memo = memoize_plain_prefix(128, reset_during_compute)
    tokens = list(range(4096))
    assert memo(request(tokens)) == memo(request(tokens)) == stock(request(tokens))
    assert starting_blocks == [0, 0]
