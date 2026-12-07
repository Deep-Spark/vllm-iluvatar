# SPDX-License-Identifier: Apache-2.0
"""MTP scratch storage must not change P's execution or its TP head shards."""

from types import SimpleNamespace

import pytest
import torch
from vllm.config import KVTransferConfig
from vllm.distributed.kv_transfer.kv_connector.v1.ssm_conv_transfer_utils import (
    derive_mamba_conv_split,
)
from vllm.model_executor.layers.mamba.mamba_utils import get_conv_state_layout
from vllm.v1.attention.backends.registry import MambaAttentionBackendEnum
from vllm.v1.kv_cache_interface import MambaSpec

from vllm_iluvatar.distributed.kv_transfer.kv_connector.v1.opt_nixl.worker import (
    NixlConnectorWorker,
)
from vllm_iluvatar.models.glm5next.kda import IluGlm5NextLinearAttention
from vllm_iluvatar.models.glm5next.model import (
    IluGlm5NextForCausalLM,
    IluGlm5NextForConditionalGeneration,
)
from vllm_iluvatar.models.glm5next.pd_state import state_storage_speculative_tokens


def state_spec(tp, local_tokens, shared_tokens=None, connector="OptNixlConnector"):
    transfer = None
    if shared_tokens is not None:
        transfer = KVTransferConfig(
            kv_connector=connector,
            kv_role="kv_producer",
            kv_connector_extra_config={"mamba_conv_speculative_tokens": shared_tokens},
        )
    config = SimpleNamespace(
        kv_transfer_config=transfer,
        num_speculative_tokens=local_tokens,
        parallel_config=SimpleNamespace(tensor_parallel_size=tp),
        model_config=SimpleNamespace(
            hf_config=SimpleNamespace(
                linear_num_heads=64,
                linear_head_dim=128,
                linear_conv_kernel_dim=4,
            )
        ),
    )
    layer = SimpleNamespace(
        tp_size=tp,
        num_heads=64,
        head_dim=128,
        conv_size=4,
        num_spec=local_tokens,
        _conv_storage_tokens=state_storage_speculative_tokens(
            config, "mamba_conv_speculative_tokens", local_tokens
        ),
    )
    shapes = IluGlm5NextLinearAttention.get_state_shape(layer)
    assert IluGlm5NextForCausalLM.get_mamba_state_shape_from_config(config) == shapes
    assert (
        IluGlm5NextForConditionalGeneration.get_mamba_state_shape_from_config(config)
        == shapes
    )
    assert layer.num_spec == local_tokens
    return MambaSpec(
        block_size=4352,
        shapes=shapes,
        dtypes=(torch.bfloat16, torch.bfloat16),
        mamba_type=MambaAttentionBackendEnum.GDN_ATTN,
    )


@pytest.fixture(autouse=True)
def ds_layout(monkeypatch):
    monkeypatch.setenv("VLLM_SSM_CONV_STATE_LAYOUT", "DS")
    get_conv_state_layout.cache_clear()
    yield
    get_conv_state_layout.cache_clear()


def test_standalone_conv_history_keeps_the_original_local_speculation():
    assert state_spec(1, 0).shapes[0] == (24576, 3)
    assert state_spec(2, 3).shapes[0] == (12288, 6)


@pytest.mark.parametrize("decode_rank", [0, 1])
def test_shared_history_transfers_all_tp_shards_with_native_descriptors(decode_rank):
    prefill, decode = state_spec(1, 0, 3), state_spec(2, 3, 3)
    assert prefill.shapes[0] == (24576, 6)
    assert decode.shapes[0] == (12288, 6)
    assert prefill.shapes[1] == (64, 128, 128)
    assert decode.shapes[1] == (32, 128, 128)
    p = derive_mamba_conv_split(prefill, 1)
    d = derive_mamba_conv_split(decode, 2)
    local = p.local_conv_offsets + [(p.ssm_sizes[0], p.ssm_sizes[1])]
    remote = d.local_conv_offsets + [(d.ssm_sizes[0], d.ssm_sizes[1])]
    worker = NixlConnectorWorker.__new__(NixlConnectorWorker)
    worker.tp_rank, worker.tp_world_size, worker.total_num_kv_heads = 0, 1, 64
    layout = worker._adjust_remote_xfer_layout(
        remote_tp_rank=decode_rank,
        remote_tp_size=2,
        remote_dp_rank=0,
        local_ptr_ids=[0],
        remote_ptr_ids=[0],
        local_descs=[local],
        remote_descs=[remote],
        local_block_strides=[prefill.page_size_bytes],
        remote_block_strides=[decode.page_size_bytes],
        kv_specs=[prefill],
    )
    assert layout.pointer_write == [True]
    assert layout.remote.desc == [remote]
    assert layout.local.desc == [
        [(offset + decode_rank * size // 2, size // 2) for offset, size in local]
    ]


@pytest.mark.parametrize("shared_tokens", [-1, 2, True, 3.5, "3"])
def test_conv_storage_rejects_invalid_or_insufficient_shared_tokens(shared_tokens):
    with pytest.raises(ValueError, match="must be an integer"):
        state_spec(2, 3, shared_tokens)


def test_conv_storage_option_requires_the_negotiating_connector():
    with pytest.raises(ValueError, match="requires OptNixlConnector"):
        state_spec(1, 0, 3, "OtherConnector")
