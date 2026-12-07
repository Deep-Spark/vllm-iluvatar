# SPDX-License-Identifier: Apache-2.0
"""Mamba handoff moves one state across different checkpoint policies."""

from dataclasses import replace

import pytest
import torch
from vllm.v1.kv_cache_interface import MambaSpec, MLAAttentionSpec

from vllm_iluvatar.distributed.kv_transfer.kv_connector.v1.opt_nixl.layer_mapping import (
    LayerMappingPlanner,
    RegistrationView,
)
from vllm_iluvatar.distributed.kv_transfer.kv_connector.v1.opt_nixl.worker import (
    NixlConnectorWorker,
)


def state_view(tokens, mode):
    return RegistrationView(
        ptr={"state": [0]},
        block_stride={"state": [128]},
        desc={"state": [[(0, 16), (16, 8), (24, 8), (32, 64), (0, 96)]]},
        num_blocks={"state": [8]},
        group={"state": [2]},
        kernel_blocks={"state": [1]},
        block_tokens={"state": [tokens]},
        backend={"state": "GDN_ATTN"},
        mamba_cache_modes={"state": mode} if mode is not None else {},
    )


def select(local_mode="none", remote_mode="align", *, spec=None, remote=None):
    if spec is None:
        spec = MambaSpec(
            block_size=132096,
            shapes=((16,), (32,)),
            dtypes=(torch.float16, torch.float16),
            mamba_cache_mode=local_mode,
        )
    worker = NixlConnectorWorker.__new__(NixlConnectorWorker)
    view = state_view(132096, local_mode)
    for field, value in {
        "layer_ptr_mapping": view.ptr,
        "layer_block_len_mapping": view.block_stride,
        "layer_desc_mapping": view.desc,
        "layer_num_blocks_mapping": view.num_blocks,
        "layer_group_mapping": view.group,
        "layer_kernel_blocks_mapping": view.kernel_blocks,
        "layer_block_tokens_mapping": view.block_tokens,
        "layer_backend_mapping": view.backend,
        "_layer_specs": {"state": spec},
    }.items():
        setattr(worker, field, value)
    planner = LayerMappingPlanner(
        local=worker._registration_view(),
        layer_specs={"state": spec},
        layer_global_index={"state": 2},
        pp_layer_start=2,
        num_layers=1,
        local_tp_size=1,
        has_mamba=True,
    )
    return planner.select(
        local_start=0,
        local_end=1,
        remote=remote or state_view(4352, remote_mode),
        remote_tp_size=2,
    )


@pytest.mark.parametrize("local_mode", ["none", "align"])
@pytest.mark.parametrize("remote_mode", ["none", "align"])
def test_single_running_state_allows_different_checkpoint_token_widths(
    local_mode, remote_mode
):
    pair = select(local_mode, remote_mode)[0].pointers[0]
    assert pair.kernel_blocks == 1
    assert pair.local_desc == [(0, 16), (16, 8), (24, 8), (32, 64)]


@pytest.mark.parametrize("remote_mode", [None, "all", "unknown"])
def test_different_token_widths_require_an_advertised_single_state_policy(remote_mode):
    with pytest.raises(ValueError, match="block size differs"):
        select(remote_mode=remote_mode)


def test_attention_token_width_mismatch_is_still_rejected():
    spec = MLAAttentionSpec(
        block_size=132096, num_kv_heads=1, head_size=16, dtype=torch.float16
    )
    with pytest.raises(ValueError, match="block size differs"):
        select(spec=spec)


def test_single_state_policy_does_not_allow_different_kernel_splits():
    remote = replace(state_view(4352, "align"), kernel_blocks={"state": [2]})
    with pytest.raises(ValueError, match="kernel blocks per block differ"):
        select(remote=remote)
