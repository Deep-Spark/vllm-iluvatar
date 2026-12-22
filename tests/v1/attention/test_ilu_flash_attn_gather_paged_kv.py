# SPDX-License-Identifier: Apache-2.0
"""Unit tests for ivcore30 BF16 D=256 paged KV gather dispatch in ilu_flash_attn."""

from __future__ import annotations

import pytest
import torch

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
    q = _make_fake_cuda(torch.empty((1024, 12, 256), dtype=torch.bfloat16), 0x100000)
    k_cache = _make_fake_cuda(
        torch.empty((256, 2, 32, 256), dtype=torch.bfloat16), 0x200000
    )
    v_cache = _make_fake_cuda(
        torch.empty((256, 2, 32, 256), dtype=torch.bfloat16), 0x400000
    )
    cu_q = _make_fake_cuda(torch.tensor([0, 1024], dtype=torch.int32), 0x600000)
    cu_k = _make_fake_cuda(torch.tensor([0, 4096], dtype=torch.int32), 0x601000)
    bt = _make_fake_cuda(torch.zeros((2, 128), dtype=torch.int32), 0x602000)
    return dict(
        q=q,
        key_cache=k_cache,
        value_cache=v_cache,
        cu_seqlens_q=cu_q,
        cu_seqlens_k=cu_k,
        max_seqlen_q=1024,
        max_seqlen_k=4096,
        causal=True,
        alibi_slopes=None,
        sinks=None,
        window_size=(-1, -1),
        block_table=bt,
        softcap=0.0,
    )


def test_gather_paged_kv_prefill_hit_and_scratch_reuse(monkeypatch):
    fa._PREFILL_KV_GATHER_SCRATCH.clear()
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
    fa._PREFILL_KV_GATHER_SCRATCH.clear()


@pytest.mark.parametrize(
    "override",
    [
        {"causal": False},
        {"max_seqlen_q": 512},
        {"max_seqlen_k": 2048},
        {"window_size": (128, 0)},
        {"alibi_slopes": torch.ones(12)},
        {"sinks": torch.ones(12)},
        {"softcap": 50.0},
        {"block_table": None},
        {"cu_seqlens_k": None},
        # Power-of-two GQA >= 4 (Hq=16, Hkv=4 -> g=4) already uses fast paged kernel.
        {
            "q": _make_fake_cuda(
                torch.empty((1024, 16, 256), dtype=torch.bfloat16), 0x100000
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
