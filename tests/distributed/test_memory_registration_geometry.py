"""Scheduler-block registrations of shared layer-outer and block-outer views."""

from types import SimpleNamespace

import pytest
import torch
from vllm.v1.kv_cache_interface import FullAttentionSpec, MLAAttentionSpec

from vllm_iluvatar.distributed.kv_transfer.kv_connector.v1.opt_nixl.handshake_validation import (
    validate_descriptor_geometry,
)
from vllm_iluvatar.distributed.kv_transfer.kv_connector.v1.opt_nixl.memory_registration import (
    MemoryRegistrationPlanner,
    TensorRegistration,
)
from vllm_iluvatar.distributed.kv_transfer.kv_connector.v1.opt_nixl.worker import (
    NixlConnectorWorker,
)


@pytest.mark.parametrize("block_outer", [False, True])
def test_bf16_multiple_owner_views_share_one_registered_allocation(block_outer):
    pages, rows, width, layers = 3, 4, 16, 2
    page_bytes = rows * width * 2
    owner_stride = page_bytes if block_outer else page_bytes * pages
    block_stride = page_bytes * layers if block_outer else page_bytes
    size = page_bytes * pages * layers
    config = SimpleNamespace(
        kv_cache_tensors=[
            SimpleNamespace(
                offset=0,
                layer_stride=owner_stride,
                block_stride=block_stride,
                size=size,
                layers=["a", "b"],
            )
        ]
    )
    planner = MemoryRegistrationPlanner(config)
    raw = torch.empty(size, dtype=torch.uint8)
    spec = MLAAttentionSpec(
        block_size=rows, num_kv_heads=1, head_size=width, dtype=torch.bfloat16
    )
    registrations = []
    for index, name in enumerate(("a", "b")):
        cache = torch.as_strided(
            raw.view(torch.bfloat16),
            (pages, rows, width),
            (block_stride // 2, width, 1),
            index * owner_stride // 2,
        )
        geometry = planner.describe(
            layer_name=name, tensor=cache, spec=spec, num_blocks=pages
        )
        assert geometry.registration_base == raw.data_ptr()
        assert geometry.registration_nbytes == size
        assert geometry.payload_segments == ((index * owner_stride, page_bytes),)
        assert geometry.descriptor_span <= size
        registrations.append(geometry)
    validate_descriptor_geometry(
        local_ptr=[0, 0],
        remote_ptr=[0, 0],
        local_desc=[r.payload_segments for r in registrations],
        remote_desc=[r.payload_segments for r in registrations],
        local_block_len=[block_stride] * 2,
        remote_block_len=[block_stride] * 2,
        layer_desc=[spec] * 2,
    )


def test_overlay_alias_has_identical_address_geometry():
    raw = torch.empty(192, dtype=torch.uint8)
    config = SimpleNamespace(
        kv_cache_tensors=[
            SimpleNamespace(
                offset=0, layer_stride=64, block_stride=64, size=192, layers=[name]
            )
            for name in ("a", "alias")
        ]
    )
    spec = MLAAttentionSpec(
        block_size=2, num_kv_heads=1, head_size=16, dtype=torch.bfloat16
    )
    cache = raw.view(torch.bfloat16).view(3, 2, 16)
    planner = MemoryRegistrationPlanner(config)
    assert planner.describe(
        layer_name="a", tensor=cache, spec=spec, num_blocks=3
    ) == planner.describe(layer_name="alias", tensor=cache, spec=spec, num_blocks=3)


def test_mixed_page_pool_uses_view_relative_block_origin():
    # A preceding, differently sized layer need not end on an indexer page.
    pages, page_bytes, origin = 3, 96, 512
    size = origin + 2 * pages * page_bytes
    raw = torch.arange(size, dtype=torch.int64).to(torch.uint8)
    config = SimpleNamespace(
        kv_cache_tensors=[
            SimpleNamespace(
                offset=origin,
                layer_stride=pages * page_bytes,
                block_stride=page_bytes,
                size=size,
                layers=["indexer_a", "indexer_b"],
            )
        ]
    )
    planner = MemoryRegistrationPlanner(config)
    spec = MLAAttentionSpec(
        block_size=1, num_kv_heads=1, head_size=page_bytes, dtype=torch.uint8
    )
    for index, name in enumerate(config.kv_cache_tensors[0].layers):
        offset = origin + index * pages * page_bytes
        cache = torch.as_strided(
            raw, (pages, 1, page_bytes), (page_bytes, page_bytes, 1), offset
        )
        geometry = planner.describe(
            layer_name=name, tensor=cache, spec=spec, num_blocks=pages
        )
        assert offset % page_bytes != 0
        assert geometry.payload_segments == ((offset, page_bytes),)
        validate_descriptor_geometry(
            local_ptr=[0],
            remote_ptr=[0],
            local_desc=[geometry.payload_segments],
            remote_desc=[geometry.payload_segments],
            local_block_len=[page_bytes],
            remote_block_len=[page_bytes],
            layer_desc=[spec],
        )
        # Descriptor addressing must select exactly each tensor row, including
        # the final page, without copying the preceding layer or its padding.
        for block in range(pages):
            start = offset + block * geometry.block_stride
            torch.testing.assert_close(
                raw[start : start + page_bytes], cache[block].flatten()
            )


@pytest.mark.parametrize("offset,length", [(96, 65), (256, 64)])
def test_global_offsets_still_reject_cross_page_or_allocation_overrun(offset, length):
    registration = TensorRegistration(
        registration_base=1 << 40,
        registration_nbytes=384,
        block_stride=64,
        payload_segments=((offset, length),),
        num_blocks=3,
        kernel_blocks=1,
        device_id=0,
    )
    with pytest.raises(ValueError, match="stride|span"):
        registration.validate("layer")


def test_tensor_stride_disagreement_is_rejected():
    raw = torch.empty(384, dtype=torch.uint8)
    cache = raw.view(torch.bfloat16).view(6, 2, 16)[::2]
    planner = MemoryRegistrationPlanner(SimpleNamespace(kv_cache_tensors=[]))
    spec = MLAAttentionSpec(
        block_size=2, num_kv_heads=1, head_size=16, dtype=torch.bfloat16
    )
    with pytest.raises(ValueError, match="allocation size|stride disagreement"):
        planner.describe(layer_name="layer", tensor=cache, spec=spec, num_blocks=3)


def test_descriptor_geometry_retains_cross_block_bounds_check():
    with pytest.raises(ValueError, match="exceeds block stride"):
        validate_descriptor_geometry(
            local_ptr=[0],
            remote_ptr=[0],
            local_desc=[[(3 * 64 + 32, 65)]],
            remote_desc=[[(0, 40)]],
            local_block_len=[64],
            remote_block_len=[64],
            layer_desc=[None],
        )


def test_descriptor_geometry_rejects_multi_segment_span_larger_than_stride():
    with pytest.raises(ValueError, match="exceeds block stride"):
        validate_descriptor_geometry(
            local_ptr=[0],
            remote_ptr=[0],
            local_desc=[[(96, 16), (144, 32)]],
            remote_desc=[[(0, 16), (48, 32)]],
            local_block_len=[64],
            remote_block_len=[64],
            layer_desc=[None],
        )


def test_hybrid_attention_segments_use_payload_with_global_layer_offset():
    worker = NixlConnectorWorker.__new__(NixlConnectorWorker)
    worker._has_mamba = True
    spec = FullAttentionSpec(
        block_size=4, num_kv_heads=2, head_size=4, dtype=torch.float32
    )
    payload = spec.page_size_bytes
    registration = TensorRegistration(
        registration_base=1 << 40,
        registration_nbytes=4096,
        block_stride=2 * payload,
        payload_segments=((1024, payload),),
        num_blocks=3,
        kernel_blocks=1,
        device_id=0,
    )
    assert worker._transfer_segments(spec, registration) == [
        (1024, payload // 2),
        (1024 + payload // 2, payload // 2),
        (1024, payload),
    ]
