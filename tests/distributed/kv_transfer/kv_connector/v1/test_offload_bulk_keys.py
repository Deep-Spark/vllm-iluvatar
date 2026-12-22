# SPDX-License-Identifier: Apache-2.0

from functools import wraps
from types import SimpleNamespace
from unittest.mock import Mock

from vllm.distributed.kv_transfer.kv_connector.v1.offloading import scheduler as stock

from vllm_iluvatar.models.deepseek_v41.perf.ivcore30.runtime.offload_bulk_keys import (
    BulkRequestOffloadState,
    install_bulk_keys,
)


def scheduler():
    offload = object.__new__(stock.OffloadingConnectorScheduler)
    offload._req_status = {}
    offload.manager = Mock()
    offload.config = SimpleNamespace(
        kv_group_configs=tuple(
            SimpleNamespace(
                group_idx=i, hashes_per_chunk=stride, tokens_per_chunk=64 * stride
            )
            for i, stride in enumerate((1, 2, 4, 16))
        )
    )
    return offload


def test_growing_and_duplicate_offload_keys_keep_request_positions():
    reference, candidate = scheduler(), scheduler()
    install_bulk_keys(candidate)
    req = SimpleNamespace(
        request_id="r",
        kv_transfer_params={"max_offload_tokens": 256},
        kv_hints=None,
        block_hashes=[],
    )
    reference.on_new_request(req)
    candidate.on_new_request(req)
    left, right = (owner._req_status["r"] for owner in (reference, candidate))
    assert type(left) is stock.RequestOffloadState
    assert type(right) is BulkRequestOffloadState
    assert left.max_offload_tokens == right.max_offload_tokens == 256
    candidate.manager.on_new_request.assert_called_once_with(right.req_context)
    assert right.offloading_context is candidate.manager.on_new_request.return_value

    for limit in (0, 1, 2, 16, 16, 128, 129, 1030):
        req.block_hashes = [bytes([i % 13]) for i in range(limit)]
        left.update_offload_keys()
        right.update_offload_keys()
        assert right.group_states == left.group_states
        assert (
            right.req_context._offload_key_positions
            == left.req_context._offload_key_positions
        )

    # An overridden request context setter remains observable for every new key.
    setter = right.req_context.set_offload_key_position
    right.req_context.set_offload_key_position = Mock(wraps=setter)
    req.block_hashes += [b"final", b"new"]
    left.update_offload_keys()
    right.update_offload_keys()
    assert right.req_context.set_offload_key_position.called
    assert right.group_states == left.group_states
    assert (
        right.req_context._offload_key_positions
        == left.req_context._offload_key_positions
    )


def test_custom_scheduler_and_request_callback_are_preserved():
    class CustomScheduler(stock.OffloadingConnectorScheduler):
        pass

    custom = object.__new__(CustomScheduler)
    install_bulk_keys(custom)
    assert "on_new_request" not in vars(custom)
    candidate = scheduler()
    override = candidate.on_new_request = Mock()
    install_bulk_keys(candidate)
    assert candidate.on_new_request is override


def test_custom_key_encoding_before_and_after_install(monkeypatch):
    original = stock.make_offload_key
    candidate = scheduler()
    install_bulk_keys(candidate)

    @wraps(original)
    def custom_key(block_hash, group_idx):
        return original(b"tag" + block_hash, group_idx)

    monkeypatch.setattr(stock, "make_offload_key", custom_key)
    other = scheduler()
    install_bulk_keys(other)
    assert "on_new_request" not in vars(other)
    req = SimpleNamespace(
        request_id="r",
        kv_transfer_params=None,
        kv_hints=None,
        block_hashes=[b"a", b"b"],
    )
    for owner in (candidate, other):
        owner.on_new_request(req)
        owner._req_status["r"].update_offload_keys()
    left, right = (owner._req_status["r"] for owner in (candidate, other))
    assert left.group_states == right.group_states
    assert (
        left.req_context._offload_key_positions
        == right.req_context._offload_key_positions
    )


def test_class_level_position_setter_is_respected(monkeypatch):
    candidate = scheduler()
    install_bulk_keys(candidate)
    original = stock.ReqContext.set_offload_key_position
    calls = []

    def observe(context, key, position):
        calls.append(position)
        return original(context, key, position)

    monkeypatch.setattr(stock.ReqContext, "set_offload_key_position", observe)
    req = SimpleNamespace(
        request_id="r", kv_transfer_params=None, kv_hints=None, block_hashes=[b"a"]
    )
    candidate.on_new_request(req)
    candidate._req_status["r"].update_offload_keys()
    assert calls == [64]
