# SPDX-License-Identifier: Apache-2.0
"""Cache geometry for a TP1 producer without MTP and a TP2/MTP5 consumer."""

from types import SimpleNamespace

import pytest
import torch
from vllm.distributed.kv_transfer.kv_connector.v1.nixl.base_worker import (
    NixlBaseConnectorWorker,
)
from vllm.distributed.kv_transfer.kv_connector.v1.ssm_conv_transfer_utils import (
    MambaConvSplitInfo,
)
from vllm.model_executor.layers.mamba import mamba_utils
from vllm.v1.kv_cache_interface import KVCacheConfig, KVCacheGroupSpec, MambaSpec

from vllm_iluvatar.distributed.kv_transfer.kv_connector.v1.ilu_mooncake.layout import (
    compute_store_topology_namespace,
)
from vllm_iluvatar.distributed.kv_transfer.kv_connector.v1.ilu_nixl_push.base_worker import (
    IluNixlPushWorkerMixin,
)
from vllm_iluvatar.models.glm5next.attention import IluGlm5NextTailCache
from vllm_iluvatar.models.glm5next.kda import IluGlm5NextLinearAttention
from vllm_iluvatar.models.glm5next.model import (
    IluGlm5NextForCausalLM,
    IluGlm5NextForConditionalGeneration,
)
from vllm_iluvatar.models.glm5next.pd_state import state_storage_speculative_tokens


def connector(name, **extra):
    return {"kv_connector": name, "kv_connector_extra_config": extra}


def config(transfer, tp=1, local=0):
    return SimpleNamespace(
        kv_transfer_config=transfer,
        num_speculative_tokens=local,
        parallel_config=SimpleNamespace(tensor_parallel_size=tp),
        model_config=SimpleNamespace(
            hf_config=SimpleNamespace(
                linear_num_heads=64, linear_head_dim=128, linear_conv_kernel_dim=4
            )
        ),
    )


@pytest.mark.parametrize(
    ("options", "width", "ring"),
    [
        ({}, 3, 4),
        ({"mamba_conv_speculative_tokens": 5}, 8, 4),
        ({"kpool_tail_speculative_tokens": 5}, 3, 16),
        (
            {"mamba_conv_speculative_tokens": 5, "kpool_tail_speculative_tokens": 5},
            8,
            16,
        ),
    ],
)
def test_multiconnector_storage_is_independent_of_execution(
    options, width, ring, monkeypatch
):
    monkeypatch.setattr(mamba_utils, "get_conv_state_layout", lambda: "DS")
    p = config(
        connector(
            "MultiConnector",
            connectors=[
                connector("IluNixlPushConnector", **options),
                connector("IluMooncakeStoreConnector"),
            ],
        )
    )
    d = config(connector("IluNixlPushConnector"), tp=2, local=5)
    for cfg, expected, expected_ring in ((p, width, ring), (d, 8, 16)):
        tp = cfg.parallel_config.tensor_parallel_size
        layer = SimpleNamespace(
            tp_size=tp,
            num_heads=64,
            head_dim=128,
            conv_size=4,
            _conv_storage_tokens=state_storage_speculative_tokens(
                cfg, "mamba_conv_speculative_tokens", cfg.num_speculative_tokens
            ),
        )
        shapes = ((24576 // tp, expected), (64 // tp, 128, 128))
        assert IluGlm5NextLinearAttention.get_state_shape(layer) == shapes
        assert IluGlm5NextForCausalLM.get_mamba_state_shape_from_config(cfg) == shapes
        assert (
            IluGlm5NextForConditionalGeneration.get_mamba_state_shape_from_config(cfg)
            == shapes
        )
        tail = SimpleNamespace(
            _index_kpool=4, cache_config=SimpleNamespace(block_size=4608), head_dim=128
        )
        assert (
            IluGlm5NextTailCache.get_kv_cache_spec(tail, cfg).block_size
            == expected_ring
        )
    assert p.num_speculative_tokens == 0
    assert d.num_speculative_tokens == 5


@pytest.mark.parametrize("bad", [True, 4, -1, "5"])
def test_invalid_storage_geometry_is_rejected(bad):
    p = config(connector("IluNixlPushConnector", mamba_conv_speculative_tokens=bad))
    with pytest.raises(ValueError, match="must be an integer"):
        state_storage_speculative_tokens(p, "mamba_conv_speculative_tokens", 5)


def test_conflicting_transports_cannot_size_the_same_cache():
    key = "mamba_conv_speculative_tokens"
    c = config(
        connector(
            "MultiConnector",
            connectors=[
                connector("IluNixlPushConnector", **{key: 5}),
                connector("OptNixlConnector", **{key: 3}),
            ],
        )
    )
    with pytest.raises(ValueError, match="Conflicting"):
        state_storage_speculative_tokens(c, key, 0)


def test_standalone_and_legacy_transport():
    key = "mamba_conv_speculative_tokens"
    assert state_storage_speculative_tokens(config(None), key, 3) == 3
    assert (
        state_storage_speculative_tokens(
            config(connector("OptNixlConnector", **{key: 5})), key, 0
        )
        == 5
    )
    with pytest.raises(ValueError, match="requires"):
        state_storage_speculative_tokens(
            config(connector("IluMooncakeStoreConnector", **{key: 5})), key, 0
        )


@pytest.mark.parametrize(
    ("local_tp", "remote_tp", "local_rank"), [(1, 2, 0), (2, 1, 1), (1, 1, 0)]
)
def test_push_requires_same_conv_pitch_across_tp(local_tp, remote_tp, local_rank):
    width = 8
    local_proj = 8192 // local_tp
    remote_proj = 8192 // remote_tp
    local_conv_bytes = 3 * local_proj * width * 2
    remote_conv_bytes = 3 * remote_proj * width * 2
    ratio = local_tp // remote_tp if local_tp >= remote_tp else -(remote_tp // local_tp)
    worker = SimpleNamespace(
        world_size=local_tp,
        tp_rank=local_rank,
        transfer_topo=SimpleNamespace(tp_ratio=lambda size: ratio),
        _mamba_ssm_size=(local_conv_bytes, 4194304 // local_tp),
        _conv_decomp=MambaConvSplitInfo(
            width, (local_proj,) * 3, 2, (local_conv_bytes, 4194304 // local_tp)
        ),
        _stack_descs=NixlBaseConnectorWorker._stack_descs,
    )
    peer = SimpleNamespace(
        ssm_sizes=(remote_conv_bytes, 4194304 // remote_tp),
        physical_blocks_per_logical_kv_block=1,
        num_blocks=1,
        block_strides=[4718592],
        transfer_regions=[],
        kv_caches_base_addr=[0],
        device_id=0,
    )
    build = IluNixlPushWorkerMixin._build_pp_mamba_remote
    addresses = build(worker, peer, [0], remote_tp)[:, 0].tolist()
    shard = local_rank * local_proj * width * 2 if local_tp > remote_tp else 0
    assert addresses[:3] == [i * remote_proj * width * 2 + shard for i in range(3)]
    assert addresses[3] == remote_conv_bytes + local_rank * (4194304 // local_tp)

    peer.ssm_sizes = (3 * remote_proj * 3 * 2, peer.ssm_sizes[1])
    with pytest.raises(ValueError, match="mamba_conv_speculative_tokens"):
        build(worker, peer, [0], remote_tp)
    assert build(worker, peer, [], remote_tp).shape == (0, 3)


def test_store_separates_equal_padded_pages_with_different_conv_pitch():
    def store_namespace(width):
        cfg = config(connector("IluNixlPushConnector"))
        cfg.model_config.architectures = ["Glm5NextForConditionalGeneration"]
        cfg.parallel_config.pipeline_parallel_size = 1
        spec = MambaSpec(
            block_size=2304,
            shapes=((24576, width), (64, 128, 128)),
            dtypes=(torch.bfloat16, torch.float32),
            page_size_padded=4718592,
        )
        cache = KVCacheConfig(
            num_blocks=8,
            kv_cache_tensors=[],
            kv_cache_groups=[KVCacheGroupSpec(["model.layers.0.self_attn"], spec)],
        )
        return compute_store_topology_namespace(cfg, cache, hash_block_size=2304)

    assert store_namespace(3) != store_namespace(8)
    assert store_namespace(8) == store_namespace(8)
