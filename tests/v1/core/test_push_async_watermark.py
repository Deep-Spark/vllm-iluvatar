# SPDX-License-Identifier: Apache-2.0
"""Decode admission protects the shared pool until an inbound WRITE can run."""

import ast
import textwrap
from types import SimpleNamespace

import pytest
import torch
from vllm import SamplingParams
from vllm.config import CacheConfig, KVTransferConfig, ParallelConfig
from vllm.distributed.kv_transfer.kv_connector.v1.base import KVConnectorRole
from vllm.distributed.kv_transfer.kv_connector.v1.multi_connector import MultiConnector
from vllm.distributed.kv_transfer.kv_connector.v1.offloading_connector import (
    OffloadingConnector,
)
from vllm.v1.core.kv_cache_manager import KVCacheManager
from vllm.v1.core.sched import scheduler as community
from vllm.v1.kv_cache_interface import (
    FullAttentionSpec,
    KVCacheConfig,
    KVCacheGroupSpec,
)
from vllm.v1.request import Request, RequestStatus

from vllm_iluvatar.distributed.kv_transfer.kv_connector.v1.ilu_nixl_push import (
    IluNixlPushConnector,
)
from vllm_iluvatar.ilu_patch.general_patches.kv_transfer import (
    patch_push_watermark as watermark,
)
from vllm_iluvatar.ilu_patch.general_patches.models.deepseek_v41 import (
    patch_prefix_replay_alignment as replay,
)
from vllm_iluvatar.ilu_patch.general_patches.scheduler import (
    patch_schedule as patch,
)

_BLOCK_SIZE = 64


@pytest.fixture
def waiting_budget(upstream_schedule):
    rule = watermark.SCHEDULE_TRANSFORM
    tree = ast.parse(patch._compose(textwrap.dedent(upstream_schedule), (rule,)))
    (assignment,) = (
        node
        for node in ast.walk(tree)
        if isinstance(node, ast.Assign)
        and isinstance(node.value, ast.Call)
        and isinstance(node.value.func, ast.Name)
        and node.value.func.id == "_ilu_waiting_kv_budget"
    )
    (allocation,) = (
        node
        for node in ast.walk(tree)
        if isinstance(node, ast.Call)
        and any(keyword.arg == "has_scheduled_reqs" for keyword in node.keywords)
    )
    budget_args = {
        keyword.arg: keyword.value.id
        for keyword in allocation.keywords
        if keyword.arg in ("has_scheduled_reqs", "reserved_blocks")
    }
    assert budget_args == {
        "has_scheduled_reqs": "has_watermark_peer",
        "reserved_blocks": "reserved_blocks",
    }
    installed = compile(
        ast.Expression(assignment.value), "<Scheduler.schedule>", "eval"
    )

    def get(scheduler, request, load_kv_async):
        return eval(
            installed,
            {rule.helper_name: rule.helper},
            {"self": scheduler, "request": request, "load_kv_async": load_kv_async},
        )

    return get


@pytest.fixture
def decode_scheduler():
    def create(*, topology="multi", watermark=0.1, role="kv_consumer"):
        spec = FullAttentionSpec(
            block_size=_BLOCK_SIZE, num_kv_heads=1, head_size=1, dtype=torch.float32
        )
        kv_config = KVCacheConfig(
            num_blocks=100,
            kv_cache_tensors=[],
            kv_cache_groups=[KVCacheGroupSpec(["attention"], spec)],
        )
        push = {
            "kv_connector": "IluNixlPushConnector",
            "kv_connector_module_path": IluNixlPushConnector.__module__,
            "kv_role": role,
        }
        offload = {
            "kv_connector": "OffloadingConnector",
            "kv_role": "kv_both",
            "kv_connector_extra_config": {"cpu_bytes_to_use": 2**20},
        }
        if topology == "multi":
            connector_cls = MultiConnector
            transfer = {
                "kv_connector": "MultiConnector",
                "kv_role": "kv_both",
                "kv_connector_extra_config": {"connectors": [offload, push]},
            }
        elif topology == "offload":
            connector_cls, transfer = OffloadingConnector, offload
        else:
            connector_cls, transfer = IluNixlPushConnector, push

        config = SimpleNamespace(
            kv_transfer_config=KVTransferConfig(**transfer),
            parallel_config=ParallelConfig(),
            scheduler_config=SimpleNamespace(disable_hybrid_kv_cache_manager=True),
            cache_config=CacheConfig(
                block_size=_BLOCK_SIZE, enable_prefix_caching=False
            ),
            model_config=SimpleNamespace(
                model="test-model",
                dtype=torch.float32,
                use_mla=False,
                hf_text_config=SimpleNamespace(num_hidden_layers=1),
                get_total_num_kv_heads=lambda: 1,
            ),
            kv_events_config=None,
            speculative_config=None,
            use_v2_model_runner=False,
        )
        scheduler = object.__new__(community.Scheduler)
        scheduler.connector = connector_cls(
            config, KVConnectorRole.SCHEDULER, kv_config
        )
        scheduler.running = []
        scheduler._inflight_prefills = set()
        scheduler.failed_recving_kv_req_ids = set()
        scheduler.finished_recving_kv_req_ids = set()
        scheduler.needs_kv_cache_zeroing = False
        scheduler.prefix_replay_tokens = 0
        scheduler.max_model_len = 100 * _BLOCK_SIZE
        scheduler.block_size = _BLOCK_SIZE
        scheduler.num_spec_tokens = 3
        scheduler.num_lookahead_tokens = 0
        scheduler.kv_cache_manager = KVCacheManager(
            kv_config,
            max_model_len=scheduler.max_model_len,
            scheduler_block_size=_BLOCK_SIZE,
            hash_block_size=_BLOCK_SIZE,
            enable_caching=False,
            watermark=watermark,
        )
        if topology == "multi":
            assert isinstance(
                scheduler.connector.sub_connectors[0], OffloadingConnector
            )
            assert isinstance(
                scheduler.connector.sub_connectors[1], IluNixlPushConnector
            )
        return scheduler

    return create


def make_request(name, blocks, *, remote=False):
    request = Request(
        name, [1] * (blocks * _BLOCK_SIZE), SamplingParams(max_tokens=1000), None
    )
    if remote:
        request.kv_transfer_params = {"do_remote_prefill": True}
    return request


def allocate(
    scheduler,
    request,
    budget=(0, False),
    *,
    load_kv_async=False,
    lookahead=0,
):
    reserved, has_peer = budget
    new_blocks = scheduler.kv_cache_manager.allocate_slots(
        request,
        0 if load_kv_async else request.num_tokens - request.num_computed_tokens,
        num_external_computed_tokens=request.num_tokens if load_kv_async else 0,
        num_lookahead_tokens=lookahead,
        delay_cache_blocks=load_kv_async,
        full_sequence_must_fit=True,
        reserved_blocks=reserved,
        has_scheduled_reqs=has_peer,
    )
    if new_blocks is not None and load_kv_async:
        request.status = RequestStatus.WAITING_FOR_REMOTE_KVS
        request.num_computed_tokens = request.num_prompt_tokens
        scheduler._inflight_prefills.add(request)
    return new_blocks


def finish_receive(scheduler, request, *, failed=False):
    if failed:
        request.num_computed_tokens = 0
        scheduler.failed_recving_kv_req_ids.add(request.request_id)
    scheduler.finished_recving_kv_req_ids.add(request.request_id)
    assert scheduler._handle_blocked_waiting_request(request)
    assert request.status == RequestStatus.WAITING


@pytest.mark.parametrize("topology", ["direct", "multi"])
@pytest.mark.parametrize("incoming", ["async", "local", "replay-rounds-to-zero"])
def test_first_admissions_leave_room_for_the_waiting_peer(
    decode_scheduler, waiting_budget, topology, incoming
):
    scheduler = decode_scheduler(topology=topology)
    first = make_request("first", 72, remote=True)
    assert (
        allocate(
            scheduler, first, waiting_budget(scheduler, first, True), load_kv_async=True
        )
        is not None
    )

    second = make_request("second", 26, remote=incoming != "local")
    load_kv_async = incoming == "async"
    if incoming == "replay-rounds-to-zero":
        scheduler.prefix_replay_tokens = 128
        ext_tokens, load_kv_async = replay.align_prefix_replay_ext_tokens(
            scheduler, second, _BLOCK_SIZE - 1, True, 0
        )
        assert (ext_tokens, load_kv_async) == (0, False)
    expected_reserved = 2 if load_kv_async else 1
    budget = waiting_budget(scheduler, second, load_kv_async)
    assert budget == (expected_reserved, True)
    assert allocate(scheduler, second, budget, load_kv_async=load_kv_async) is None

    scheduler.kv_cache_manager.free(first)
    scheduler._inflight_prefills.remove(first)
    budget = waiting_budget(scheduler, second, load_kv_async)
    assert allocate(scheduler, second, budget, load_kv_async=load_kv_async) is not None


@pytest.mark.parametrize("first_completed", ["large", "small"])
def test_already_admitted_reads_can_resume_in_either_completion_order(
    decode_scheduler, waiting_budget, first_completed
):
    scheduler = decode_scheduler()
    large, small = make_request("large", 72), make_request("small", 18)
    # Set up two already-admitted WRITEs at a free-block count below watermark.
    for request in (large, small):
        assert allocate(scheduler, request, load_kv_async=True) is not None
    assert (
        scheduler.kv_cache_manager.block_pool.get_num_free_blocks()
        < scheduler.kv_cache_manager.watermark_blocks
    )
    first, second = (large, small) if first_completed == "large" else (small, large)
    finish_receive(scheduler, first)
    budget = waiting_budget(scheduler, first, False)
    assert budget == (1, False)
    assert allocate(scheduler, first, budget, lookahead=_BLOCK_SIZE) is not None
    scheduler.running.append(first)
    scheduler._inflight_prefills.remove(first)

    finish_receive(scheduler, second)
    budget = waiting_budget(scheduler, second, False)
    assert budget == (0, False)
    assert allocate(scheduler, second, budget, lookahead=_BLOCK_SIZE) is not None


def test_replay_that_rewinds_to_zero_keeps_its_prior_admission(
    decode_scheduler, waiting_budget
):
    scheduler = decode_scheduler()
    first, peer = make_request("replay", 2), make_request("peer", 72)
    for request in (first, peer):
        assert allocate(scheduler, request, load_kv_async=True) is not None
    scheduler.prefix_replay_tokens = 2 * _BLOCK_SIZE
    finish_receive(scheduler, first)
    assert first.num_computed_tokens == 0
    assert waiting_budget(scheduler, first, False) == (1, False)


def test_failed_receive_retries_as_new_after_releasing_blocks(
    decode_scheduler, waiting_budget
):
    scheduler = decode_scheduler()
    peer, failed = make_request("peer", 72), make_request("failed", 26)
    for request in (peer, failed):
        assert allocate(scheduler, request, load_kv_async=True) is not None
    finish_receive(scheduler, failed, failed=True)
    assert failed in scheduler._inflight_prefills
    assert not any(scheduler.kv_cache_manager.get_blocks(failed.request_id).blocks)

    budget = waiting_budget(scheduler, failed, False)
    assert budget == (1, True)
    assert allocate(scheduler, failed, budget) is None
    finish_receive(scheduler, peer)
    assert waiting_budget(scheduler, peer, False) == (0, False)


def test_resume_checks_physical_capacity_and_the_other_reservation(
    decode_scheduler, waiting_budget
):
    scheduler = decode_scheduler()
    peer, ready = make_request("peer", 72), make_request("ready", 18)
    for request in (peer, ready):
        assert allocate(scheduler, request, load_kv_async=True) is not None
    filler = make_request("running", 8)
    assert allocate(scheduler, filler) is not None
    scheduler.running.append(filler)
    finish_receive(scheduler, ready)
    budget = waiting_budget(scheduler, ready, False)
    assert budget == (1, False)
    assert scheduler.kv_cache_manager.block_pool.get_num_free_blocks() == 1
    assert allocate(scheduler, ready, budget, lookahead=_BLOCK_SIZE) is None
    assert allocate(scheduler, ready, budget, lookahead=0) is not None


@pytest.mark.parametrize(
    ("topology", "watermark", "role", "enabled"),
    [
        ("multi", 0, "kv_consumer", False),
        ("offload", 0.1, "kv_consumer", False),
        ("multi", 0.1, "kv_producer", False),
        ("multi", 0.1, "kv_both", True),
    ],
)
def test_connector_role_and_zero_watermark_preserve_upstream_budget(
    decode_scheduler, waiting_budget, topology, watermark, role, enabled
):
    scheduler = decode_scheduler(topology=topology, watermark=watermark, role=role)
    peer, incoming = make_request("peer", 72), make_request("incoming", 26)
    assert allocate(scheduler, peer, load_kv_async=True) is not None
    assert waiting_budget(scheduler, incoming, False) == (int(enabled), enabled)
    assert waiting_budget(scheduler, incoming, True) == (2, enabled)
    scheduler.running.append(peer)
    assert waiting_budget(scheduler, incoming, False) == (int(enabled), True)
