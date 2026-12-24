# SPDX-License-Identifier: Apache-2.0
"""Unit tests for ivcore30 BF16 D=256 paged KV gather dispatch in ilu_flash_attn."""

from __future__ import annotations

from unittest.mock import Mock

import pytest
import torch
from conftest import requires_corex30

from vllm_iluvatar.v1.attention.backends import ilu_flash_attn as fa


def _make_fake_cuda(tensor: torch.Tensor, base_ptr: int) -> torch.Tensor:
    class _FakeCuda(torch.Tensor):
        @property
        def is_cuda(self) -> bool:
            return True

        def data_ptr(self) -> int:
            return base_ptr

    return tensor.as_subclass(_FakeCuda)


def _valid_args():
    # Non-power-of-two GQA geometry: Hq=12, Hkv=2 (g=6), D=256, block_size=32.
    q = _make_fake_cuda(torch.empty((4096, 12, 256), dtype=torch.bfloat16), 0x100000)
    k_cache = _make_fake_cuda(
        torch.empty((256, 2, 32, 256), dtype=torch.bfloat16), 0x200000
    )
    v_cache = _make_fake_cuda(
        torch.empty((256, 2, 32, 256), dtype=torch.bfloat16), 0x400000
    )
    cu_q = _make_fake_cuda(torch.tensor([0, 4096], dtype=torch.int32), 0x600000)
    cu_k = _make_fake_cuda(torch.tensor([0, 4096], dtype=torch.int32), 0x601000)
    bt = _make_fake_cuda(torch.zeros((2, 128), dtype=torch.int32), 0x602000)
    return dict(
        q=q,
        key_cache=k_cache,
        value_cache=v_cache,
        cu_seqlens_q=cu_q,
        cu_seqlens_k=cu_k,
        max_seqlen_q=4096,
        max_seqlen_k=4096,
        causal=True,
        alibi_slopes=None,
        sinks=None,
        window_size=(-1, -1),
        block_table=bt,
        softcap=0.0,
    )


def test_gather_paged_kv_prefill_hit_and_scratch_reuse(monkeypatch):
    monkeypatch.setattr(fa, "_PREFILL_KV_GATHER_SCRATCH", {})
    calls = []

    def _fake_gather(kc, vc, bt, cu_k, max_k, *, k_out, v_out):
        calls.append(
            (
                tuple(kc.shape),
                tuple(bt.shape),
                int(max_k),
                tuple(k_out.shape),
                tuple(v_out.shape),
            )
        )
        return k_out, v_out

    monkeypatch.setattr(fa, "is_ivcore30", lambda: True)
    monkeypatch.setattr(fa.torch.cuda, "is_current_stream_capturing", lambda: False)
    monkeypatch.setattr(fa.ixf_ops, "gather_paged_kv", _fake_gather, raising=False)

    stream = object()
    monkeypatch.setattr(torch.cuda, "current_stream", lambda device: stream)
    memory = Mock(return_value=(1 << 30, 1 << 30))
    monkeypatch.setattr(torch.cuda, "mem_get_info", memory)
    orig_empty = torch.empty

    def _cpu_empty(shape, *, dtype=None, device=None):
        return orig_empty(shape, dtype=dtype, device="cpu")

    monkeypatch.setattr(fa.torch, "empty", _cpu_empty)

    args = _valid_args()
    res = fa._maybe_gather_paged_kv_for_prefill(**args)
    assert res is not None
    k_out, v_out = res
    assert k_out.shape == (4096, 2, 256)
    assert v_out.shape == (4096, 2, 256)
    # block_table had 2 rows while batch_sz=1 -> helper must slice bt[:1].
    assert calls == [
        ((256, 2, 32, 256), (1, 128), 4096, (4096, 2, 256), (4096, 2, 256))
    ]
    # The first allocation should fit 4K rows. Growing beyond 4K should
    # amortize subsequent small increases without retaining the old 64K floor.
    allocated = k_out.untyped_storage().nbytes()
    assert allocated == k_out.numel() * k_out.element_size()
    args.update(max_seqlen_k=4097)
    larger_k, larger_v = fa._maybe_gather_paged_kv_for_prefill(**args)
    assert larger_k.data_ptr() != k_out.data_ptr()
    assert larger_v.data_ptr() != v_out.data_ptr()
    args.update(max_seqlen_k=8192)
    reused_k, reused_v = fa._maybe_gather_paged_kv_for_prefill(**args)
    assert reused_k.data_ptr() == larger_k.data_ptr()
    assert reused_v.data_ptr() == larger_v.data_ptr()
    assert memory.call_count == 2

    # A different stream must not overwrite the first stream's workspace.
    monkeypatch.setattr(torch.cuda, "current_stream", lambda device: object())
    assert fa._maybe_gather_paged_kv_for_prefill(**args) is None
    assert len(calls) == 3


def test_prefill_kv_growth_falls_back_before_gather(monkeypatch):
    args = _valid_args()
    monkeypatch.setattr(fa, "is_ivcore30", lambda: True)
    monkeypatch.setattr(fa, "_PREFILL_KV_GATHER_SCRATCH", {})
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
    stream = object()
    monkeypatch.setattr(torch.cuda, "current_stream", lambda device: stream)
    gather = Mock()
    monkeypatch.setattr(fa.ixf_ops, "gather_paged_kv", gather, raising=False)
    memory = Mock(return_value=(8 << 20, 1 << 30))
    monkeypatch.setattr(torch.cuda, "mem_get_info", memory)
    assert fa._maybe_gather_paged_kv_for_prefill(**args) is not None
    # The delta fits but the new 16 MiB pair does not.
    args["max_seqlen_k"] = 4097
    assert fa._maybe_gather_paged_kv_for_prefill(**args) is None
    assert not fa._PREFILL_KV_GATHER_SCRATCH
    memory.return_value = (16 << 20, 1 << 30)
    with monkeypatch.context() as patch:
        patch.setattr(
            torch, "empty_like", Mock(side_effect=torch.cuda.OutOfMemoryError)
        )
        assert fa._maybe_gather_paged_kv_for_prefill(**args) is None
        assert not fa._PREFILL_KV_GATHER_SCRATCH
    gather.assert_called_once()
    assert fa._maybe_gather_paged_kv_for_prefill(**args) is not None


@requires_corex30
@pytest.mark.parametrize("rows", [4096, 126976])
def test_prefill_kv_growth_releases_old_pair_before_allocation(monkeypatch, rows):
    monkeypatch.setattr(fa, "_PREFILL_KV_GATHER_SCRATCH", {})
    device = torch.device("cuda", torch.cuda.current_device())
    # Count requested bytes so allocator rounding and cached blocks from
    # earlier tests do not change the measured lifetime of the two pairs.
    before = torch.cuda.memory_stats(device)["requested_bytes.all.current"]
    assert fa._prefill_kv_scratch(device, rows, 2) is not None
    torch.cuda.reset_peak_memory_stats(device)
    assert fa._prefill_kv_scratch(device, rows + 1, 2) is not None
    # Two BF16 tensors, two heads, 256 values per row.
    expected = (rows + 4096) * 2 * 2 * 256 * 2
    peak = torch.cuda.memory_stats(device)["requested_bytes.all.peak"]
    assert peak - before == expected


@pytest.mark.parametrize(
    "override",
    [
        {"causal": False},
        {"max_seqlen_q": 512},
        # Q length 1024 at 12 heads regresses even when max_seqlen_q is padded.
        {
            "q": _make_fake_cuda(
                torch.empty((1024, 12, 256), dtype=torch.bfloat16), 0x100000
            )
        },
        {"max_seqlen_k": 2048},
        {"window_size": (128, 0)},
        {"alibi_slopes": torch.ones(12)},
        {"sinks": torch.ones(12)},
        {"softcap": 50.0},
        {"block_table": None},
        {"cu_seqlens_k": None},
        # Ratios 2 and 4 stay paged, even above the query-work threshold.
        {
            "q": _make_fake_cuda(
                torch.empty((4096, 12, 256), dtype=torch.bfloat16), 0x100000
            ),
            "key_cache": _make_fake_cuda(
                torch.empty((256, 6, 32, 256), dtype=torch.bfloat16), 0x200000
            ),
            "value_cache": _make_fake_cuda(
                torch.empty((256, 6, 32, 256), dtype=torch.bfloat16), 0x400000
            ),
        },
        {
            "q": _make_fake_cuda(
                torch.empty((4096, 16, 256), dtype=torch.bfloat16), 0x100000
            ),
            "key_cache": _make_fake_cuda(
                torch.empty((256, 4, 32, 256), dtype=torch.bfloat16), 0x200000
            ),
            "value_cache": _make_fake_cuda(
                torch.empty((256, 4, 32, 256), dtype=torch.bfloat16), 0x400000
            ),
        },
        # Unaligned key_cache data_ptr -> must reject.
        {
            "key_cache": _make_fake_cuda(
                torch.empty((256, 2, 32, 256), dtype=torch.bfloat16), 0x200002
            ),
        },
        # Exceeds 131072 token scratch cap -> must reject.
        {"max_seqlen_k": 200000},
    ],
)
def test_gather_paged_kv_prefill_rejection_guards(monkeypatch, override):
    monkeypatch.setattr(fa, "is_ivcore30", lambda: True)
    monkeypatch.setattr(fa.torch.cuda, "is_current_stream_capturing", lambda: False)
    monkeypatch.setattr(
        fa.ixf_ops,
        "gather_paged_kv",
        lambda *a, **kw: (_ for _ in ()).throw(AssertionError("should not be called")),
        raising=False,
    )
    args = _valid_args()
    args.update(override)
    assert fa._maybe_gather_paged_kv_for_prefill(**args) is None


def test_gather_paged_kv_prefill_rejects_non_ivcore30_and_missing_op(monkeypatch):
    args = _valid_args()
    monkeypatch.setattr(fa, "is_ivcore30", lambda: False)
    assert fa._maybe_gather_paged_kv_for_prefill(**args) is None

    monkeypatch.setattr(fa, "is_ivcore30", lambda: True)
    monkeypatch.delattr(fa.ixf_ops, "gather_paged_kv", raising=False)
    assert fa._maybe_gather_paged_kv_for_prefill(**args) is None


@requires_corex30
@torch.inference_mode()
def test_gather_paged_kv_prefill_matches_paged_attention(monkeypatch):
    """Exercise the public ixformer op on interleaved, shuffled, ragged KV."""
    monkeypatch.setattr(fa, "_PREFILL_KV_GATHER_SCRATCH", {})
    gen = torch.Generator(device="cuda").manual_seed(458)
    opts = dict(device="cuda", dtype=torch.bfloat16, generator=gen)
    q = torch.randn((4096, 12, 256), **opts)
    cache = torch.randn((256, 2, 32, 512), **opts)
    k, v = cache.chunk(2, dim=-1)
    table = torch.randperm(256, device="cuda", generator=gen, dtype=torch.int32).view(
        2, 128
    )
    common = dict(
        q=q,
        cu_seqlens_q=torch.tensor([0, 3072, 4096], dtype=torch.int32, device="cuda"),
        cu_seqlens_k=torch.tensor([0, 4096, 6145], dtype=torch.int32, device="cuda"),
        max_seqlen_q=3072,
        max_seqlen_k=4096,
        causal=True,
    )
    gathered = fa._maybe_gather_paged_kv_for_prefill(
        **common,
        key_cache=k,
        value_cache=v,
        block_table=table,
        softcap=0.0,
        window_size=(-1, -1),
        alibi_slopes=None,
        sinks=None,
    )
    assert gathered is not None
    for src, dst in zip((k, v), gathered):
        rows = src.index_select(0, table.flatten()).transpose(1, 2).reshape(-1, 2, 256)
        torch.testing.assert_close(dst[:6145], rows[:6145], rtol=0, atol=0)
    ref = fa.flash_attn_varlen_func(**common, k=k, v=v, block_table=table)
    out = fa.flash_attn_varlen_func(**common, k=gathered[0], v=gathered[1])
    torch.testing.assert_close(out, ref, atol=2e-3, rtol=2e-2)
