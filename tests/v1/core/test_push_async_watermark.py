# SPDX-License-Identifier: Apache-2.0
"""A pending inbound WRITE needs the same KV headroom as a running request."""

import ast
from types import SimpleNamespace

import torch
from vllm import SamplingParams
from vllm.v1.core.kv_cache_manager import KVCacheManager
from vllm.v1.core.sched import scheduler as community
from vllm.v1.kv_cache_interface import (
    FullAttentionSpec,
    KVCacheConfig,
    KVCacheGroupSpec,
)
from vllm.v1.request import Request

from vllm_iluvatar.distributed.kv_transfer.kv_connector.v1.ilu_nixl_push import (
    IluNixlPushConnector,
)
from vllm_iluvatar.ilu_patch.general_patches import patch_pp_spec_schedule as patch


def test_two_async_writes_leave_watermark_until_first_peer_frees_its_blocks():
    # Exercise the admission argument actually installed in Scheduler.schedule
    # against a real block pool, including the second load in the same pass.
    patch._apply()
    tree = ast.parse(community.Scheduler.schedule._ilu_pp_spec_schedule_source)
    (arg,) = (
        n.value
        for n in ast.walk(tree)
        if isinstance(n, ast.keyword) and n.arg == "has_scheduled_reqs"
    )
    peer_check = compile(ast.Expression(arg), "<installed Scheduler.schedule>", "eval")
    scheduler = SimpleNamespace(
        running=[],
        connector=object.__new__(IluNixlPushConnector),
        _inflight_prefills=set(),
    )
    size = 64
    spec = FullAttentionSpec(
        block_size=size, num_kv_heads=1, head_size=1, dtype=torch.float32
    )
    config = KVCacheConfig(
        num_blocks=100,
        kv_cache_tensors=[],
        kv_cache_groups=[KVCacheGroupSpec(["attention"], spec)],
    )
    manager = KVCacheManager(
        config,
        max_model_len=100 * size,
        scheduler_block_size=size,
        hash_block_size=size,
        enable_caching=False,
        watermark=0.1,
    )

    def request(name, blocks):
        return Request(
            name, [1] * (blocks * size), SamplingParams(max_tokens=1000), None
        )

    def admit(req):
        has_peer = eval(
            peer_check,
            vars(community),
            {
                "self": scheduler,
                "request": req,
                "load_kv_async": True,
            },
        )
        return manager.allocate_slots(
            req,
            0,
            num_external_computed_tokens=req.num_prompt_tokens,
            delay_cache_blocks=True,
            full_sequence_must_fit=True,
            has_scheduled_reqs=has_peer,
        )

    first, second = request("first", 72), request("second", 26)
    assert admit(first) is not None
    scheduler._inflight_prefills.add(first)
    assert admit(second) is None
    manager.free(first)
    scheduler._inflight_prefills.remove(first)
    assert admit(second) is not None
    manager.free(second)
    assert admit(request("only", 96)) is not None


def test_only_other_inflight_pushes_count_as_running_during_async_admission():
    peer, request = object(), object()
    scheduler = SimpleNamespace(
        running=[],
        connector=object.__new__(IluNixlPushConnector),
        _inflight_prefills={request},
    )
    assert not patch._has_watermark_peer(scheduler, request, True)
    scheduler._inflight_prefills.add(peer)
    assert patch._has_watermark_peer(scheduler, request, True)
    assert not patch._has_watermark_peer(scheduler, request, False)
    scheduler.connector = object()
    assert not patch._has_watermark_peer(scheduler, request, True)
    scheduler.running.append(peer)
    assert patch._has_watermark_peer(scheduler, request, False)
