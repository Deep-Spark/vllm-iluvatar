# SPDX-License-Identifier: Apache-2.0
"""P without MTP must use D's tail storage while keeping its own execution."""

from types import SimpleNamespace

import pytest
import torch
from vllm.config import KVTransferConfig
from vllm.v1.kv_cache_interface import KpoolTailSpec

from vllm_iluvatar.distributed.kv_transfer.kv_connector.v1.opt_nixl.scheduler import (
    transfer_slice,
)
from vllm_iluvatar.distributed.kv_transfer.kv_connector.v1.opt_nixl.worker import (
    NixlConnectorWorker,
)
from vllm_iluvatar.models.glm5next.attention import IluGlm5NextTailCache


def cache_spec(local_tokens, shared_tokens=None, connector="OptNixlConnector"):
    transfer = None
    if shared_tokens is not None:
        transfer = KVTransferConfig(
            kv_connector=connector,
            kv_role="kv_producer",
            kv_connector_extra_config={"kpool_tail_speculative_tokens": shared_tokens},
        )
    config = SimpleNamespace(
        num_speculative_tokens=local_tokens, kv_transfer_config=transfer
    )
    cache = SimpleNamespace(
        _index_kpool=4, head_dim=128, cache_config=SimpleNamespace(block_size=4352)
    )
    spec = IluGlm5NextTailCache.get_kv_cache_spec(cache, config)
    assert config.num_speculative_tokens == local_tokens
    return spec


@pytest.mark.parametrize("local_tokens,expected_ring", [(0, 4), (3, 8)])
def test_standalone_tail_geometry_is_unchanged(local_tokens, expected_ring):
    assert cache_spec(local_tokens).block_size == expected_ring


def test_pd_roles_share_the_same_ring_without_enabling_prefill_mtp():
    prefill, decode = cache_spec(0, 3), cache_spec(3, 3)
    assert prefill.block_size == decode.block_size == 8
    assert prefill.page_size_bytes == decode.page_size_bytes == 4096


def test_non_prefix_cacheable_tail_is_transferred_as_one_running_state():
    spec = cache_spec(0, 3)
    assert not spec.prefix_cacheable
    assert transfer_slice(spec) == slice(0, 1)


@pytest.mark.parametrize("shared_tokens", [-1, 2, True, 3.5, "3"])
def test_invalid_or_insufficient_shared_speculation_is_rejected(shared_tokens):
    with pytest.raises(ValueError, match="must be an integer"):
        cache_spec(3, shared_tokens)


def test_option_is_scoped_to_the_connector_that_negotiates_the_geometry():
    with pytest.raises(ValueError, match="requires OptNixlConnector"):
        cache_spec(0, 3, "OtherConnector")


def tail_layout(local_rank, local_tp, remote_rank, remote_tp):
    worker = NixlConnectorWorker.__new__(NixlConnectorWorker)
    worker.tp_rank = local_rank
    worker.tp_world_size = local_tp
    # The model has many attention heads, but tail key/gate projections use
    # disable_tp=True. They are replicated storage, not attention-head shards.
    worker.total_num_kv_heads = 64
    spec = KpoolTailSpec(
        block_size=8,
        num_kv_heads=2,
        head_size=128,
        head_size_v=0,
        dtype=torch.bfloat16,
        sliding_window=8,
    )
    return worker._adjust_remote_xfer_layout(
        remote_tp_rank=remote_rank,
        remote_tp_size=remote_tp,
        remote_dp_rank=0,
        local_ptr_ids=[0],
        remote_ptr_ids=[0],
        local_descs=[[(0, 2048), (2048, 2048)]],
        remote_descs=[[(0, 2048), (2048, 2048)]],
        local_block_strides=[4096],
        remote_block_strides=[4096],
        kv_specs=[spec],
    )


@pytest.mark.parametrize("remote_rank", [0, 1])
def test_prefill_sends_the_complete_tail_to_each_decode_tp_replica(remote_rank):
    layout = tail_layout(0, 1, remote_rank, 2)
    assert layout.pointer_write == [True]
    assert layout.local.desc == layout.remote.desc == [[(0, 2048), (2048, 2048)]]


@pytest.mark.parametrize("local_rank", [0, 1])
def test_replicated_tail_uses_one_writer_when_local_tp_is_larger(local_rank):
    layout = tail_layout(local_rank, 2, 0, 1)
    assert layout.pointer_write == [local_rank == 0]
