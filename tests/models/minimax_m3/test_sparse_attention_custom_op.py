# SPDX-License-Identifier: Apache-2.0
"""Unit tests for MiniMax-M3 sparse attention custom-op + fake (V4 pattern)."""

from __future__ import annotations

from types import SimpleNamespace

import torch

from tests.conftest import requires_cuda
from vllm_iluvatar.models.minimax_m3 import attention as m3_attn
from vllm_iluvatar.models.minimax_m3 import (
    sparse_attention as m3_sparse,
)


def test_custom_op_registered():
    assert hasattr(torch.ops.vllm, "ilu_minimax_m3_sparse_attention")


def test_fake_impl_is_noop():
    qkv = torch.empty(2, 16)
    positions = torch.zeros(2, dtype=torch.long)
    out = torch.zeros(2, 8)
    assert (
        m3_attn.ilu_minimax_m3_sparse_attention_fake(qkv, positions, out, "layer.attn")
        is None
    )
    assert torch.equal(out, torch.zeros(2, 8))


def test_trampoline_dispatches_to_attention_impl(monkeypatch):
    calls: list[tuple] = []

    class _Layer:
        layer_name = "test.attn"

        def attention_impl(self, qkv, positions, out):
            calls.append((qkv, positions, out))
            out.fill_(1.0)

    layer = _Layer()

    class _Ctx:
        no_compile_layers = {layer.layer_name: layer}

    monkeypatch.setattr(m3_attn, "get_forward_context", lambda: _Ctx())

    qkv = torch.zeros(2, 16)
    positions = torch.zeros(2, dtype=torch.long)
    out = torch.zeros(2, 8)
    m3_attn.ilu_minimax_m3_sparse_attention(qkv, positions, out, layer.layer_name)

    assert len(calls) == 1
    assert calls[0][0] is qkv and calls[0][2] is out
    assert torch.all(out == 1.0)


def test_profile_forward_still_calls_custom_op_and_o_proj(monkeypatch):
    op_calls: list[str] = []

    class _Projection:
        def __call__(self, hidden_states):
            return hidden_states, None

    class _OProj:
        def __call__(self, attn_out):
            return attn_out.new_zeros((attn_out.shape[0], 16)), None

    class _Layer:
        layer_name = "layer.attn"
        qkv_proj = _Projection()
        o_proj = _OProj()
        q_size = 16
        kv_cache = torch.empty(0)

    def _op(qkv, positions, out, layer_name):
        op_calls.append(layer_name)
        out.zero_()

    monkeypatch.setattr(torch.ops.vllm, "ilu_minimax_m3_sparse_attention", _op)

    hidden_states = torch.randn(8, 16)
    output = m3_attn.MiniMaxM3SparseAttention.forward(
        _Layer(),
        positions=torch.arange(8),
        hidden_states=hidden_states,
    )

    assert op_calls == ["layer.attn"]
    assert output.shape == hidden_states.shape
    assert torch.count_nonzero(output) == 0


def test_profile_attention_impl_allocates_row_temps_and_reserves_tcu(
    monkeypatch,
):
    refs: list[int] = []

    class _Impl:
        def reserve_prefill_workspace(self, ref):
            refs.append(ref)

    class _Layer:
        impl = _Impl()
        kv_cache = torch.empty(0)
        q_size = 12
        index_q_size = 4

    class _Ctx:
        attn_metadata = None

    monkeypatch.setattr(m3_attn, "get_forward_context", lambda: _Ctx())

    qkv = torch.randn(8, 16)
    out = torch.ones(8, 12)
    m3_attn.MiniMaxM3SparseAttention.attention_impl(
        _Layer(),
        qkv,
        positions=torch.arange(8),
        out=out,
    )

    assert refs == [8]
    assert torch.count_nonzero(out) == 0


@requires_cuda
def test_prefill_adapters_match_causal_attention_on_device(monkeypatch):
    """Exercise the actual positional arguments with distinct Q/KV head counts."""
    from ixformer.inference.backend_registry import registry

    from vllm_iluvatar.models.minimax_m3 import sparse_attention as mxfp8

    assert (
        registry.resolve("minimax_m3_sparse_attn", "ixformer_perf") == "ixformer_perf"
    )
    gen = torch.Generator(device="cuda").manual_seed(209)
    q = torch.randn(2, 4, 128, device="cuda", dtype=torch.bfloat16, generator=gen)
    kv = torch.randn(1, 2, 128, 256, device="cuda", dtype=torch.bfloat16, generator=gen)
    topk = torch.zeros(2, 2, 1, device="cuda", dtype=torch.int32)
    table = torch.zeros(1, 1, device="cuda", dtype=torch.int32)
    cu = torch.tensor([0, 2], device="cuda", dtype=torch.int32)
    seq = torch.tensor([5], device="cuda", dtype=torch.int32)
    prefix = torch.tensor([3], device="cuda", dtype=torch.int32)
    scale = 128**-0.5
    k = kv[0, :, :5, :128].float().repeat_interleave(2, dim=0)
    v = kv[0, :, :5, 128:].float().repeat_interleave(2, dim=0)
    score = q.float().transpose(0, 1) @ k.transpose(1, 2) * scale
    visible = (
        torch.arange(5, device="cuda")[None, :]
        <= torch.tensor([3, 4], device="cuda")[:, None]
    )
    expected = (score.masked_fill(~visible, -torch.inf).softmax(-1) @ v).transpose(0, 1)

    out_mx = torch.empty_like(q)
    mxfp8.minimax_m3_sparse_attn(
        q, kv, topk, table, cu, seq, prefix, 2, 2, scale, out_mx
    )
    torch.testing.assert_close(out_mx.float(), expected, atol=2e-2, rtol=1e-2)

    metadata = m3_sparse.MiniMaxM3SparseMetadata(
        seq_lens=seq,
        max_seq_len=5,
        slot_mapping=torch.tensor([3, 4], device="cuda"),
        num_actual_tokens=2,
        num_decodes=0,
        num_decode_tokens=0,
        num_prefills=1,
        num_prefill_tokens=2,
        prefill=m3_sparse.MiniMaxM3SparsePrefillMetadata(
            cu,
            torch.tensor([0, 5], device="cuda", dtype=torch.int32),
            seq,
            prefix,
            table,
            2,
            5,
            1,
        ),
    )
    monkeypatch.setattr(
        m3_sparse,
        "get_forward_context",
        lambda: SimpleNamespace(attn_metadata={"layer": metadata}),
    )
    layer = SimpleNamespace(layer_name="layer", topk_indices_buffer=topk)
    impl = object.__new__(m3_sparse.MiniMaxM3SparseIxformerImpl)
    impl.head_size, impl.num_heads, impl.num_kv_heads, impl.scale = 128, 4, 2, scale
    monkeypatch.setattr(impl, "reserve_prefill_workspace", lambda n: None)
    out_w4 = torch.empty_like(q)
    assert impl.forward(layer, q, kv, out_w4) is out_w4
    torch.testing.assert_close(out_w4.float(), expected, atol=2e-2, rtol=1e-2)


def test_sparse_impl_reserves_workspace_from_shared_manager(monkeypatch):
    impl = object.__new__(m3_sparse.MiniMaxM3SparseIxformerImpl)
    impl.num_kv_heads = 2
    impl.topk_blocks = 16
    seen = {}
    expected = torch.empty(123, dtype=torch.uint8)

    class FakeWorkspaceManager:
        def get_simultaneous(self, *specs):
            seen["specs"] = specs
            return (expected,)

    def fake_size(total_q, num_kv_heads, topk):
        seen["size_args"] = (total_q, num_kv_heads, topk)
        return 123

    monkeypatch.setattr(
        m3_sparse.ixf_ops,
        "minimax_m3_sparse_attn_tcu_workspace_size",
        fake_size,
    )
    monkeypatch.setattr(
        m3_sparse,
        "current_workspace_manager",
        lambda: FakeWorkspaceManager(),
    )

    got = impl.reserve_prefill_workspace(32768)
    assert got is expected
    assert seen["size_args"] == (32768, 2, 16)
    assert seen["specs"] == (((123,), torch.uint8),)
