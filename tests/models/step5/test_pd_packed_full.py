"""Native allocator contracts for dense full-history pages, with SWA unchanged."""

from types import SimpleNamespace

import pytest
import torch
from vllm.v1.kv_cache_interface import (
    CircularBufferSpec,
    FullAttentionSpec,
    KVCacheLayout,
    KVCacheTensor,
    MLAAttentionSpec,
    SlidingWindowSpec,
    create_kv_cache_views,
)

from vllm_iluvatar.models.step5.ilu_pd.geometry import (
    normalize_specs,
    plan_cache_configs,
)


@pytest.mark.parametrize(("heads", "tokens"), [(1, 64), (2, 32), (4, 16)])
def test_dense_full_pages_preserve_other_cache_geometry(heads, tokens):
    full = FullAttentionSpec(
        block_size=16,
        num_kv_heads=heads,
        head_size=192,
        head_size_v=192,
        dtype=torch.uint8,
    )
    raw = {
        "full": full,
        "swa": SlidingWindowSpec(
            block_size=16,
            num_kv_heads=heads,
            head_size=192,
            head_size_v=192,
            dtype=torch.uint8,
            sliding_window=512,
        ),
        "ring": CircularBufferSpec(
            block_size=16,
            num_kv_heads=1,
            head_size=512,
            head_size_v=0,
            dtype=torch.bfloat16,
        ),
        "summary": MLAAttentionSpec(
            block_size=16,
            num_kv_heads=1,
            head_size=256,
            dtype=torch.uint8,
            tokens_per_state=8,
            alignment=512,
        ),
    }
    old = normalize_specs(raw)
    packed = normalize_specs(raw, pack_full_attention=True)
    assert packed["full"].block_size == tokens
    assert packed["full"].page_size_padded is None
    assert all(spec.page_size_bytes == 24576 for spec in packed.values())
    assert {key: spec for key, spec in packed.items() if key != "full"} == {
        key: spec for key, spec in old.items() if key != "full"
    }
    assert normalize_specs(packed, pack_full_attention=True) == packed
    assert raw["full"] == full
    allocation = KVCacheTensor(
        size=4 * 24576,
        layers=["full"],
        layer_stride=4 * 24576,
        block_stride=24576,
        offset=0,
    )
    raw_tensor = torch.empty(allocation.size, dtype=torch.int8, device="cpu")
    (view,) = create_kv_cache_views(
        raw_tensor,
        packed["full"],
        4,
        KVCacheLayout.LBHNC,
        allocation,
        kernel_block_size=16,
    )
    assert tuple(view.shape) == (4 * (tokens // 16), heads, 16, 384)
    assert view.untyped_storage().nbytes() == allocation.size


def test_dense_page_rejects_fractional_kernel_geometry():
    spec = FullAttentionSpec(
        block_size=16,
        num_kv_heads=3,
        head_size=192,
        head_size_v=192,
        dtype=torch.uint8,
    )
    with pytest.raises(ValueError, match="whole kernel blocks"):
        normalize_specs({"full": spec}, pack_full_attention=True)


@pytest.mark.parametrize(
    ("connector", "tokens"), [("OptNixlConnector", 64), ("IluNixlPushConnector", 16)]
)
def test_model_planner_only_packs_for_connector_with_subblock_negotiation(
    connector, tokens
):
    spec = FullAttentionSpec(
        block_size=16,
        num_kv_heads=1,
        head_size=192,
        head_size_v=192,
        dtype=torch.uint8,
    )
    config = SimpleNamespace(
        kv_transfer_config=SimpleNamespace(
            kv_role="kv_consumer", kv_connector=connector
        )
    )
    observed = []

    def planner(actual_config, normalized, memory):
        assert actual_config is config and memory == [123]
        observed.extend(normalized)
        return []

    assert plan_cache_configs(config, [{"full": spec}], [123], planner) == []
    assert observed[0]["full"].block_size == tokens
    assert spec.block_size == 16
