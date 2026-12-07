# SPDX-License-Identifier: Apache-2.0
"""Exercise the PP producer's remote KV completion fence."""

from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from vllm_iluvatar.v1.core.sched import prefill_supply


@pytest.mark.parametrize(
    "handler_name",
    ["_handle_blocked_waiting_request", "_try_promote_blocked_waiting_request"],
)
@pytest.mark.parametrize("finished_receiving", [False, True])
def test_remote_kv_is_promoted_only_after_completion(
    monkeypatch, handler_name, finished_receiving
):
    monkeypatch.setenv("VLLM_PP_LAYER_PARTITION", "1,1")
    request = SimpleNamespace(
        request_id="short",
        status=SimpleNamespace(name="WAITING_FOR_REMOTE_KVS"),
        has_encoder_inputs=False,
        num_computed_tokens=0,
        num_tokens=7,
    )
    running = SimpleNamespace(
        request_id="long",
        num_tokens_with_spec=32,
        num_computed_tokens=0,
        num_output_placeholders=0,
    )
    scheduler = SimpleNamespace(
        vllm_config=SimpleNamespace(
            kv_transfer_config=SimpleNamespace(
                is_kv_producer=True, is_kv_consumer=False
            )
        ),
        policy=SimpleNamespace(name="FCFS"),
        _pause_state=SimpleNamespace(name="UNPAUSED"),
        lora_config=None,
        hash_block_size=16,
        running=[running],
        skipped_waiting=(),
        waiting=_WaitingQueue([request]),
        finished_recving_kv_req_ids={"short"} if finished_receiving else set(),
    )

    def promote(req):
        scheduler.finished_recving_kv_req_ids.remove(req.request_id)
        req.status = SimpleNamespace(name="WAITING")

    handler = Mock(side_effect=promote)
    setattr(scheduler, handler_name, handler)
    plan = prefill_supply.plan(scheduler, budget=16)

    if finished_receiving:
        handler.assert_called_once_with(request)
        assert not scheduler.finished_recving_kv_req_ids
        assert plan.short_ids == {"short"}
        assert plan.limit("short", 16) == 7
        assert plan.limit("long", 16) == 9
    else:
        handler.assert_not_called()
        assert request.status.name == "WAITING_FOR_REMOTE_KVS"
        assert plan is None


class _WaitingQueue(list):
    def peek_request(self):
        return self[0]


@pytest.mark.parametrize(
    "block_size,budget,shared",
    [
        (4608, 4608, False),
        (4608, 8192, False),
        (4608, 9216, True),
        (9216, 8192, True),
    ],
)
def test_mamba_sharing_keeps_a_schedulable_page(
    monkeypatch, block_size, budget, shared
):
    monkeypatch.setenv("VLLM_PP_LAYER_PARTITION", "7,5,6,6,5,6,5,5")
    requests = [
        SimpleNamespace(
            request_id=name,
            num_tokens_with_spec=tokens,
            num_computed_tokens=0,
            num_output_placeholders=0,
        )
        for name, tokens in [("short", budget - 1), ("long", budget * 3)]
    ]
    scheduler = SimpleNamespace(
        vllm_config=SimpleNamespace(
            kv_transfer_config=SimpleNamespace(
                is_kv_producer=True, is_kv_consumer=False
            )
        ),
        policy=SimpleNamespace(name="FCFS"),
        _pause_state=SimpleNamespace(name="UNPAUSED"),
        lora_config=None,
        hash_block_size=256,
        running=requests,
        waiting=_WaitingQueue(),
        kv_holding_waiting=(),
        need_mamba_block_aligned_split=True,
        cache_config=SimpleNamespace(block_size=block_size),
    )
    result = prefill_supply.plan(scheduler, budget)
    assert (result is not None) is shared


def test_real_stall_shapes_progress_with_unshared_budget(monkeypatch):
    from vllm.v1.core.sched.scheduler import Scheduler

    monkeypatch.setenv("VLLM_PP_LAYER_PARTITION", "7,5,6,6,5,6,5,5")
    requests = [
        SimpleNamespace(
            request_id=str(i),
            num_tokens_with_spec=end,
            num_tokens=end,
            num_prompt_tokens=end,
            num_computed_tokens=start,
            num_output_placeholders=0,
            shared_prefix_boundary=0,
        )
        for i, (start, end) in enumerate(
            [(138240, 141778), (50688, 72705), (92160, 95077)]
        )
    ]
    scheduler = SimpleNamespace(
        vllm_config=SimpleNamespace(
            kv_transfer_config=SimpleNamespace(
                is_kv_producer=True, is_kv_consumer=False
            )
        ),
        policy=SimpleNamespace(name="FCFS"),
        _pause_state=SimpleNamespace(name="UNPAUSED"),
        lora_config=None,
        hash_block_size=256,
        running=requests,
        waiting=_WaitingQueue(),
        kv_holding_waiting=(),
        need_mamba_block_aligned_split=True,
        mamba_has_prefill_checkpoint_blocks=False,
        mamba_partial_cache_hit=True,
        mamba_shared_prefix_checkpoint=True,
        use_eagle_block_drop=False,
        max_num_scheduled_tokens=4608,
        scheduler_config=SimpleNamespace(long_prefill_token_threshold=0),
        cache_config=SimpleNamespace(block_size=4608),
    )
    legacy = prefill_supply.BudgetPlan(4608, ["0", "2"], 3538 + 2917)
    old_chunks = [
        Scheduler._mamba_block_aligned_split(
            scheduler,
            req,
            legacy.limit(req.request_id, min(prefill_supply.remaining(req), 4608)),
        )
        for req in requests
    ]
    assert old_chunks == [0, 0, 0]
    assert prefill_supply.plan(scheduler, 4608) is None
    new_chunks = [
        Scheduler._mamba_block_aligned_split(
            scheduler, req, min(prefill_supply.remaining(req), 4608)
        )
        for req in requests
    ]
    assert new_chunks == [3328, 4608, 2816]
