# SPDX-License-Identifier: Apache-2.0
"""Exercise request error outputs and async-RMA fences with the real scheduler."""

import json
import time
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch
from vllm.config import (
    CacheConfig,
    DeviceConfig,
    ModelConfig,
    SchedulerConfig,
    VllmConfig,
)
from vllm.distributed.kv_transfer.kv_connector.v1.base import KVConnectorBase_V1
from vllm.distributed.kv_transfer.kv_connector.v1.nixl.push_scheduler import (
    NixlPushConnectorScheduler,
)
from vllm.sampling_params import SamplingParams
from vllm.utils.hashing import sha256
from vllm.v1.core.kv_cache_utils import get_request_block_hasher, init_none_hash
from vllm.v1.core.sched.scheduler import Scheduler
from vllm.v1.core.single_type_kv_cache_manager import register_all_kvcache_specs
from vllm.v1.kv_cache_interface import (
    FullAttentionSpec,
    KVCacheConfig,
    KVCacheGroupSpec,
)
from vllm.v1.outputs import KVConnectorOutput, ModelRunnerOutput
from vllm.v1.request import Request, RequestStatus
from vllm.v1.structured_output import StructuredOutputManager

from vllm_iluvatar.distributed.kv_transfer.kv_connector.v1.ilu_nixl_push.push_scheduler import (
    IluNixlPushConnectorScheduler,
)
from vllm_iluvatar.ilu_patch.general_patches import patch_push_recv_timeout as patch


@pytest.fixture
def pending_receive(tmp_path):
    patch._apply()
    init_none_hash(sha256)
    (tmp_path / "config.json").write_text(
        json.dumps(
            {
                "architectures": ["OPTForCausalLM"],
                "model_type": "opt",
                "hidden_size": 64,
                "ffn_dim": 128,
                "num_attention_heads": 4,
                "num_hidden_layers": 1,
                "max_position_embeddings": 128,
                "vocab_size": 128,
                "word_embed_proj_dim": 64,
            }
        )
    )
    model = ModelConfig(
        model=str(tmp_path), max_model_len=128, skip_tokenizer_init=True
    )
    cache = CacheConfig(block_size=16, enable_prefix_caching=False)
    cache.num_gpu_blocks = 11
    config = VllmConfig(
        model_config=model,
        cache_config=cache,
        device_config=DeviceConfig("cpu"),
        scheduler_config=SchedulerConfig(
            max_num_batched_tokens=128,
            max_num_seqs=16,
            max_model_len=128,
            async_scheduling=False,
            is_encoder_decoder=model.is_encoder_decoder,
        ),
    )
    spec = FullAttentionSpec(
        block_size=16, num_kv_heads=1, head_size=16, dtype=torch.float32
    )
    kv = KVCacheConfig(
        num_blocks=11,
        kv_cache_tensors=[],
        kv_cache_groups=[KVCacheGroupSpec(["layer"], spec)],
    )
    register_all_kvcache_specs(config)
    scheduler = Scheduler(
        vllm_config=config,
        kv_cache_config=kv,
        block_size=16,
        structured_output_manager=StructuredOutputManager(config),
        log_stats=False,
    )
    handler = object.__new__(IluNixlPushConnectorScheduler)
    handler._timed_out_recv_requests = set()
    connector = Mock(spec=KVConnectorBase_V1)
    connector.connector_scheduler = handler
    connector.get_num_new_matched_tokens.return_value = (80, True)
    connector.has_pending_block_frees.return_value = False
    connector.take_events.return_value = ()
    connector.request_finished.return_value = (False, None)
    connector.get_kv_connector_stats.return_value = None
    scheduler.connector = connector
    request = Request(
        "timeout",
        [1] * 80,
        SamplingParams(max_tokens=3),
        None,
        block_hasher=get_request_block_hasher(16, sha256),
    )
    scheduler.add_request(request)
    output = scheduler.schedule()
    assert request.status == RequestStatus.WAITING_FOR_REMOTE_KVS
    return scheduler, request, handler, output


def result(completed=()):
    return ModelRunnerOutput(
        req_ids=[],
        req_id_to_index={},
        sampled_token_ids=[],
        logprobs=None,
        prompt_logprobs_dict={},
        pooler_output=[],
        kv_connector_output=KVConnectorOutput(finished_recving=set(completed)),
    )


def test_timeout_fails_without_recompute_and_holds_blocks_until_completion(
    pending_receive,
):
    scheduler, request, handler, output = pending_receive
    assert scheduler.recompute_kv_load_failures
    before = scheduler.kv_cache_manager.block_pool.get_num_free_blocks()
    handler._timed_out_recv_requests.add(request.request_id)
    responses = scheduler.update_from_output(output, result())
    assert request.status == RequestStatus.FINISHED_ERROR
    assert str(responses[0].outputs[0].finish_reason) == "error"
    assert not scheduler.waiting and not scheduler.kv_holding_waiting
    assert scheduler.kv_cache_manager.block_pool.get_num_free_blocks() == before
    assert request.request_id in scheduler.requests
    scheduler._update_from_kv_xfer_finished(
        KVConnectorOutput(finished_recving={request.request_id})
    )
    assert request.request_id not in scheduler.requests
    assert scheduler.kv_cache_manager.block_pool.get_num_free_blocks() == 10


def test_same_step_completion_wins_over_expired_deadline(pending_receive):
    scheduler, request, handler, output = pending_receive
    handler._timed_out_recv_requests.add(request.request_id)
    responses = scheduler.update_from_output(output, result([request.request_id]))
    assert not request.is_finished()
    assert not any(eco.outputs for eco in responses.values())
    assert request.request_id in scheduler.finished_recving_kv_req_ids


def test_failed_receive_cannot_mask_a_deadline_failure(pending_receive):
    scheduler, request, handler, output = pending_receive
    handler._timed_out_recv_requests.add(request.request_id)
    worker_output = result([request.request_id])
    worker_output.kv_connector_output.failed_recving = {request.request_id}
    responses = scheduler.update_from_output(output, worker_output)
    assert request.status == RequestStatus.FINISHED_ERROR
    assert str(responses[0].outputs[0].finish_reason) == "error"
    assert scheduler.kv_cache_manager.block_pool.get_num_free_blocks() == 10


def test_watchdog_exports_deadlines_once_without_synthetic_receive_completion(
    monkeypatch,
):
    handler = object.__new__(IluNixlPushConnectorScheduler)
    handler._timed_out_recv_requests = set()
    handler._push_registration_deadlines = {
        "expired": time.perf_counter() - 1,
        "live": time.perf_counter() + 60,
    }
    handler._chunk_candidates = {}
    marker = object()

    def build(self, output):
        self._push_registration_deadlines.pop("expired", None)
        return marker

    monkeypatch.setattr(NixlPushConnectorScheduler, "build_connector_meta", build)
    assert handler.build_connector_meta(None) is marker
    assert handler.take_timed_out_receives() == {"expired"}
    assert handler.take_timed_out_receives() == set()
    assert set(handler._push_registration_deadlines) == {"live"}


def test_multiconnector_only_consumes_push_timeouts(pending_receive):
    scheduler, request, handler, _ = pending_receive
    handler._timed_out_recv_requests.add(request.request_id)
    scheduler.connector = SimpleNamespace(
        sub_connectors=[object(), scheduler.connector]
    )
    assert patch._take_recv_timeouts(scheduler, None) == {request.request_id}
    assert patch._take_recv_timeouts(scheduler, None) == set()


@pytest.mark.parametrize(
    "state", [RequestStatus.FINISHED_ABORTED, RequestStatus.RUNNING]
)
def test_stale_deadline_does_not_fail_an_aborted_or_running_request(
    pending_receive, state
):
    scheduler, request, handler, _ = pending_receive
    request.status = state
    handler._timed_out_recv_requests.add(request.request_id)
    assert patch._take_recv_timeouts(scheduler, None) == set()


def test_readiness_waiting_without_timeout_is_unchanged(pending_receive):
    scheduler, request, _, output = pending_receive
    responses = scheduler.update_from_output(output, result())
    assert request.status == RequestStatus.WAITING_FOR_REMOTE_KVS
    assert not any(eco.outputs for eco in responses.values())
