"""Byte-exact P16/TP1 to D64/TP4 transfer planning without NIXL/GPU execution."""

import numpy as np
import pytest
import torch
from vllm.v1.kv_cache_interface import FullAttentionSpec, KVQuantMode

from vllm_iluvatar.distributed.kv_transfer.kv_connector.v1.opt_nixl.layer_mapping import (
    LayerMappingPlanner,
    RegistrationView,
)
from vllm_iluvatar.distributed.kv_transfer.kv_connector.v1.opt_nixl.tp_layout import (
    TpLayoutAdjuster,
)
from vllm_iluvatar.distributed.kv_transfer.kv_connector.v1.opt_nixl.worker import (
    NixlConnectorWorker,
)
from vllm_iluvatar.distributed.kv_transfer.kv_connector.v1.opt_nixl.xfer_plan import (
    build_xfer_plan,
)


def registration(tokens, kernels, count, *, capable=True, payload=24576):
    return RegistrationView(
        ptr={"kv": [0]},
        block_stride={"kv": [24576]},
        desc={"kv": [[(0, payload)]]},
        num_blocks={"kv": [count]},
        group={"kv": [0]},
        kernel_blocks={"kv": [kernels]},
        block_tokens={"kv": [tokens]},
        backend={"kv": "STEP5_SPARSE_FP8"},
        supports_attention_subblocks=capable,
    )


def plan(source_count, destination_count, rank, *, peer=None):
    source = registration(16, 1, source_count)
    destination = peer or registration(64, 4, destination_count)
    planner = LayerMappingPlanner(
        local=source,
        layer_specs={
            "kv": FullAttentionSpec(
                block_size=16,
                num_kv_heads=4,
                head_size=192,
                head_size_v=192,
                dtype=torch.uint8,
                kv_quant_mode=KVQuantMode.FP8_PER_TENSOR,
            )
        },
        layer_global_index={"kv": 0},
        pp_layer_start=0,
        num_layers=1,
        local_tp_size=1,
        has_mamba=False,
    )
    (layer,) = planner.select(
        local_start=0,
        local_end=1,
        remote=destination,
        remote_tp_size=4,
    )
    (pointer,) = layer.pointers
    assert (pointer.local_units, pointer.remote_units) == (1, 4)
    layout = TpLayoutAdjuster(0, 1, rank, 4, 0, 4, False, False).adjust(
        local_ptr_ids=[pointer.local_ptr],
        remote_ptr_ids=[pointer.remote_ptr],
        local_desc=[pointer.local_desc],
        remote_desc=[pointer.remote_desc],
        local_block_len=[pointer.local_block_stride],
        remote_block_len=[pointer.remote_block_stride],
    )
    return build_xfer_plan(NixlConnectorWorker._layer_region_pairs(layer, layout))


@pytest.mark.parametrize("tail", [1, 15, 16, 17, 63, 64, 65, 767, 768, 769])
@pytest.mark.parametrize("prefix", [0, 768])
@pytest.mark.parametrize("rank", range(4))
def test_transfer_preserves_every_valid_fp8_byte_and_unused_tail(tail, prefix, rank):
    tokens = prefix + tail
    source_pages = (tokens + 15) // 16
    destination_pages = (tail + 63) // 64
    source = np.random.default_rng(42).integers(
        0,
        256,
        size=(source_pages + 1, 4, 16, 384),
        dtype=np.uint8,
    )
    destination = np.full((destination_pages + 1, 4, 1, 16, 384), 177, np.uint8)
    before = destination.copy()
    transfer = plan(source_pages + 1, destination_pages + 1, rank)
    (group,) = transfer.per_rank
    local_ids, remote_ids = group.descriptor_ids(
        [np.arange(1, source_pages + 1).reshape(1, -1)],
        [np.arange(1, destination_pages + 1).reshape(1, -1)],
        [prefix // 64],
    )
    (local_region,) = transfer.local_regions
    (remote_region,) = transfer.remote_regions
    source_bytes = source.reshape(-1)
    destination_bytes = destination.reshape(-1)
    for local_id, remote_id in zip(local_ids, remote_ids, strict=True):
        src = local_region.offset + int(local_id) * local_region.block_stride
        dst = remote_region.offset + int(remote_id) * remote_region.block_stride
        destination_bytes[dst : dst + remote_region.length] = source_bytes[
            src : src + local_region.length
        ]
    for token in range(tail):
        source_token = prefix + token
        expected = source[1 + source_token // 16, rank, source_token % 16]
        actual = destination[1 + token // 64, (token % 64) // 16, 0, token % 16]
        np.testing.assert_array_equal(actual, expected)
    copied_tiles = (tail + 15) // 16
    np.testing.assert_array_equal(
        destination.reshape(-1, 16, 384)[4 + copied_tiles :],
        before.reshape(-1, 16, 384)[4 + copied_tiles :],
    )
    np.testing.assert_array_equal(destination[0], before[0])


@pytest.mark.parametrize(
    "peer",
    [
        registration(64, 4, 5, capable=False),
        registration(32, 2, 5, payload=12288),
        registration(64, 2, 5),
    ],
)
def test_incompatible_peer_is_rejected_before_descriptor_creation(peer):
    with pytest.raises(ValueError):
        plan(20, 5, 0, peer=peer)


def test_unbounded_or_null_receiver_ranges_are_rejected():
    transfer = plan(20, 5, 0)
    (group,) = transfer.per_rank
    for local, remote, start in [
        ([1, 2], [1], [-1]),
        ([1, 2], [1, 2], [0]),
        ([1, 2, 3, 4], [0], [0]),
    ]:
        with pytest.raises(ValueError):
            group.descriptor_ids(
                [np.array(local).reshape(1, -1)],
                [np.array(remote).reshape(1, -1)],
                start,
            )
