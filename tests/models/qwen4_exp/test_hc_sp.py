# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 Shanghai Iluvatar CoreX Semiconductor Co., Ltd.
"""Check Qwen4 HC token ownership with CPU tensors and explicit peer rows."""

from types import SimpleNamespace

import pytest
import torch
from vllm.model_executor.models import utils

from vllm_iluvatar.models.qwen4_exp import hc_sp, model


@pytest.mark.parametrize("n", [1, 4, 5])
def test_sp_rows_and_attention_sum(monkeypatch, n):
    # The second projection contributes different values on every real row.
    left = torch.arange(1, 2 * n + 1).reshape(n, 2).float()
    right = left + 10
    expected = torch.cat([left + right, torch.zeros(n % 2, 2)])
    peer = torch.cat([right, torch.zeros(n % 2, 2)])
    monkeypatch.setattr(hc_sp, "get_tensor_model_parallel_world_size", lambda: 2)
    monkeypatch.setattr(utils, "get_tensor_model_parallel_world_size", lambda: 2)
    for rank in range(2):
        monkeypatch.setattr(
            utils, "get_tensor_model_parallel_rank", lambda rank=rank: rank
        )

        def reduce_scatter(x, dim, rank=rank):
            assert dim == 0 and x.shape == peer.shape
            return (x + peer).chunk(2)[rank]

        monkeypatch.setattr(
            hc_sp, "tensor_model_parallel_reduce_scatter", reduce_scatter
        )
        local = hc_sp.scatter_attention(left)
        torch.testing.assert_close(local, expected.chunk(2)[rank])
        torch.testing.assert_close(hc_sp.shard_tokens(left + right), local)

    def gather(x, dim):
        assert dim == 0
        return torch.cat([expected.chunk(2)[0], x])

    monkeypatch.setattr(hc_sp, "tensor_model_parallel_all_gather", gather)
    torch.testing.assert_close(hc_sp.gather_tokens(local, n), left + right)


@pytest.mark.parametrize("sp", [False, True])
def test_decoder_keeps_hc_local_and_ple_unpadded(monkeypatch, sp):
    # TP rank 1 owns token 3 and one padding row. PLE and attention must
    # index three real tokens, while both HC combines operate on local rows.
    full = torch.tensor([[1.0], [2.0], [3.0]])
    local = torch.tensor([[3.0], [0.0]]) if sp else full

    def gather(x, n):
        assert sp and n == 3 and x.shape == (2, 1)
        return full * (x[0] / 3)

    def shard(x):
        assert sp and x.shape == full.shape
        return torch.cat([x[2:], torch.zeros_like(x[:1])])

    def ple(x, *args, **kwargs):
        torch.testing.assert_close(x, full)
        return x

    def attention(hidden_states, positions):
        torch.testing.assert_close(hidden_states, full * 2)
        return hidden_states

    def moe(x, *, already_sequence_parallel=False):
        assert already_sequence_parallel == sp
        torch.testing.assert_close(x, local * 4)
        return x

    monkeypatch.setattr(model, "gather_tokens", gather)
    monkeypatch.setattr(model, "shard_tokens", shard)
    monkeypatch.setattr(model, "scatter_attention", shard)
    layer = SimpleNamespace(
        hc_sp=sp,
        moe_sp=sp,
        ple=ple,
        layer_type="full_attention",
        self_attn=attention,
        mlp=moe,
        attn_hyper_connection=SimpleNamespace(mix=lambda x: (x, x, x)),
        mlp_hyper_connection=SimpleNamespace(
            combine_and_mix=lambda x, y, z: (x, x + y, z)
        ),
    )
    state, output, injection = model.Qwen4ExpDecoderLayer.forward(
        layer,
        local,
        None,
        None,
        torch.arange(3),
        input_ids=torch.arange(3),
        query_start_loc=torch.tensor([0, 3]),
        ngram_context=full,
        ple_conv_state=None,
        ple_state_indices=None,
        state_indices=None,
    )
    torch.testing.assert_close(state, local * 2)
    torch.testing.assert_close(output, local * 4)
    torch.testing.assert_close(injection, local * 2)


def test_mtp_sp_aligns_embedding_state_and_injection(monkeypatch):
    from vllm_iluvatar.models.qwen4_exp import mtp

    embeddings = torch.arange(3.0).view(3, 1)
    states = torch.arange(6.0).view(3, 2)
    injection = states + 10

    def shard(x):
        return torch.cat([x[2:], torch.zeros_like(x[:1])])

    def draft_layer(hidden_states, prev_block_output, prev_injection, **kwargs):
        torch.testing.assert_close(hidden_states, shard(states))
        torch.testing.assert_close(prev_block_output, shard(embeddings))
        torch.testing.assert_close(prev_injection, shard(injection))
        return hidden_states, prev_block_output, prev_injection

    def gather(x, n):
        assert n == 3
        full = states if x.size(1) == 2 else embeddings
        torch.testing.assert_close(x, shard(full))
        return torch.cat([full[:2], x])[:n]

    monkeypatch.setattr(
        mtp,
        "get_pp_group",
        lambda: SimpleNamespace(is_first_rank=True, is_last_rank=True),
    )
    monkeypatch.setattr(mtp, "shard_tokens", shard)
    monkeypatch.setattr(mtp, "gather_tokens", gather)
    identity = torch.nn.Identity()
    draft = SimpleNamespace(
        hc_sp=True,
        hc_count=2,
        hidden_size=1,
        mtp_start_layer_idx=40,
        num_mtp_layers=1,
        layers={"40": draft_layer},
        _embed_injection=injection,
        pre_fc_norm_embedding=identity,
        fc_embedding=identity,
        pre_fc_norm_hidden=identity,
        fc_hidden=identity,
        hyper_connection_mixer=SimpleNamespace(
            combine_and_mix=lambda x, y, z: (x, y, z)
        ),
    )
    sample, multi = mtp.Qwen4ExpMultiTokenPredictor.forward(
        draft, None, torch.arange(3), states, inputs_embeds=embeddings
    )
    torch.testing.assert_close(sample, embeddings)
    torch.testing.assert_close(multi, states)
