# SPDX-License-Identifier: Apache-2.0
"""Hybrid state handoffs must publish readiness without attention save hooks."""

from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch
from vllm.v1.core.sched.output import KVConnectorBlockState
from vllm.v1.kv_cache_interface import FullAttentionSpec, MambaSpec

from vllm_iluvatar.distributed.kv_transfer.kv_connector.v1.opt_nixl import (
    scheduler,
    worker,
)


@pytest.mark.parametrize(
    "mode,computed_tokens",
    [(None, 0), ("none", 0), ("align", 0), ("align", 16)],
)
def test_scheduler_handoff_reaches_the_matching_forward_fence(
    monkeypatch, mode, computed_tokens
):
    """Exercise constructor selection, scheduled metadata and worker readiness."""
    # Current main validates the proxy even when the transfer is mocked.
    monkeypatch.setenv("VLLM_ILU_NIXL_PROXY_ADDR", "tcp://127.0.0.1:1")
    specs = [
        FullAttentionSpec(
            block_size=16, num_kv_heads=1, head_size=8, dtype=torch.bfloat16
        )
    ]
    if mode is not None:
        specs.append(
            MambaSpec(
                block_size=32 if mode == "none" else 16,
                shapes=((8,), (8,)),
                dtypes=(torch.bfloat16, torch.bfloat16),
                mamba_cache_mode=mode,
            )
        )
    extra = {}
    transfer = SimpleNamespace(
        kv_connector="OptNixlConnector",
        kv_connector_extra_config=extra,
        kv_role="kv_producer",
        get_from_extra_config=lambda key, default=None: extra.get(key, default),
    )
    config = SimpleNamespace(
        cache_config=SimpleNamespace(block_size=16),
        parallel_config=SimpleNamespace(
            data_parallel_index=0,
            data_parallel_rank=0,
            pipeline_parallel_size=1,
            tensor_parallel_size=1,
        ),
        scheduler_config=SimpleNamespace(disable_hybrid_kv_cache_manager=False),
        kv_transfer_config=transfer,
        model_config=SimpleNamespace(
            hf_config=SimpleNamespace(model_type="glm_moe_dsa")
        ),
        use_v2_model_runner=False,
    )
    caches = SimpleNamespace(
        kv_cache_groups=[SimpleNamespace(kv_cache_spec=spec) for spec in specs]
    )
    monkeypatch.setattr(
        scheduler, "current_platform", SimpleNamespace(device_type="cuda")
    )
    monkeypatch.setattr(scheduler, "config_pipeline_bounds", lambda config: [(0, 1)])
    monkeypatch.setattr(scheduler, "_FORCE_PER_RANK_SEND", False)
    monkeypatch.setattr(scheduler.PrefixSchedulerState, "create", lambda *args: None)
    engine = scheduler.NixlConnectorScheduler(config, caches, "producer")
    try:
        request = SimpleNamespace(
            request_id="r",
            prompt_token_ids=list(range(25)),
            _all_token_ids=list(range(25)),
            num_prompt_tokens=25,
            max_tokens=1,
            kv_transfer_params={
                "do_remote_decode": True,
                "transfer_id": "r",
                "remote_engine_id": "consumer",
            },
        )
        assert engine.get_num_new_matched_tokens(request, 0) == (0, False)
        old_blocks = ([1],) if mode is None else ([1], [2])
        current_blocks = ([1, 3],)
        if mode == "none":
            current_blocks += ([2],)
        if mode == "align":
            current_blocks += ([2 if computed_tokens else 0, 4, 5],)
        scheduled = SimpleNamespace(
            scheduled_new_reqs=[
                SimpleNamespace(
                    req_id="r",
                    num_computed_tokens=computed_tokens,
                    block_ids=current_blocks if computed_tokens else old_blocks,
                )
            ],
            scheduled_cached_reqs=SimpleNamespace(req_ids=[]),
            num_scheduled_tokens={"r": 8 if computed_tokens else 16},
            kv_connector_block_state=KVConnectorBlockState(
                req_ids={"r"},
                resolve_block_ids=lambda req_id: current_blocks,
                boundary_state_offloads={},
            ),
        )
        metadata = engine.build_connector_meta(scheduled)
        if not computed_tokens:
            assert not metadata.reqs_to_send and not metadata.reqs_to_send_layerwise
            scheduled.scheduled_new_reqs = []
            scheduled.scheduled_cached_reqs = SimpleNamespace(
                req_ids=["r"],
                resumed_req_ids=set(),
                num_computed_tokens=[16],
                new_block_ids=[([3],) if mode is None else ([3], [])],
            )
            scheduled.num_scheduled_tokens = {"r": request.num_prompt_tokens - 16}
            metadata = engine.build_connector_meta(scheduled)
        endpoint = worker.NixlConnectorWorker.__new__(worker.NixlConnectorWorker)
        endpoint.is_consumer = False
        endpoint.pp_layer_start = 0
        ready = []
        endpoint._async_loop = SimpleNamespace(
            call_soon_threadsafe=lambda fn, arg: fn(arg)
        )
        endpoint._send_ready_queue = SimpleNamespace(put_nowait=ready.append)
        event = Mock()
        monkeypatch.setattr(worker, "host_kv_enabled", lambda: False)
        monkeypatch.setattr(
            worker.torch.cuda,
            "current_stream",
            lambda: SimpleNamespace(record_event=lambda: event),
        )
        endpoint.bind_connector_metadata(metadata)
        if mode is not None:
            # GLM's state kernels provide no per-layer callback. The final
            # stream fence must still make this scheduled request transferable.
            assert set(metadata.reqs_to_send) == {"r"}
            assert not metadata.reqs_to_send_layerwise
            expected_state = 4 if mode == "align" else 2
            assert metadata.reqs_to_send["r"].local_block_ids == (
                [1, 3],
                [expected_state],
            )
            endpoint.complete_model_forward()
            assert ready[0].layer_index == -1
        else:
            assert set(metadata.reqs_to_send_layerwise) == {"r"}
            assert not metadata.reqs_to_send
            endpoint.complete_model_forward()
            assert not ready
            endpoint.save_kv_layer_cuda("layer0", None, None)
            assert ready[0].layer_index == 0
        assert len(ready) == 1
        assert set(ready[0].requests) == {"r"}
        assert ready[0].cuda_event is event
        endpoint.complete_model_forward()
        assert len(ready) == 1
    finally:
        engine.shutdown()
        engine._async_loop.close()
        engine.ctx.term()
