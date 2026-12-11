# SPDX-License-Identifier: Apache-2.0
"""CPU-only tests for FP8 block-scaled MM prequant/pack caches and small-M dispatch."""

from __future__ import annotations

from types import SimpleNamespace

import torch

from vllm_iluvatar.model_executor.kernels.linear.scaled_mm import (
    ilu_fp8_block_scaled_mm as fp8_mm,
)


def test_activation_prequant_and_nt_v2_and_moe_pack_caches():
    fp8_mm.clear_activation_prequant()
    fp8_mm.clear_moe_post_ln_pack()

    a = torch.randn(4, 128, dtype=torch.bfloat16)
    q = torch.empty((4, 128), dtype=torch.float8_e4m3fn)
    s = torch.ones((4,), dtype=torch.float32)

    fp8_mm.register_activation_prequant(a, q, s)
    hit = fp8_mm.lookup_activation_prequant(a)
    assert hit is not None and hit[0] is q and hit[1] is s
    # Mismatched shape view at same data_ptr must miss.
    assert fp8_mm.lookup_activation_prequant(a[:2]) is None
    fp8_mm.unregister_activation_prequant(a)
    assert fp8_mm.lookup_activation_prequant(a) is None

    # nt_v2 cache lifecycle
    q_pack = torch.empty((4, 128), dtype=torch.float8_e4m3fn)
    s_pack = torch.ones((4,), dtype=torch.float32)
    fp8_mm.register_activation_prequant_nt_v2(a, q_pack, s_pack, 4)
    hit_v2 = fp8_mm._lookup_activation_prequant_nt_v2(a)
    assert hit_v2 is not None and hit_v2 == (q_pack, s_pack, 4)
    assert fp8_mm._lookup_activation_prequant_nt_v2(a[:2]) is None
    fp8_mm.clear_activation_prequant()
    assert fp8_mm._lookup_activation_prequant_nt_v2(a) is None

    # moe_post_ln_pack cache lifecycle
    pack = torch.empty((4, 256), dtype=torch.int8)
    fp8_mm.register_moe_post_ln_pack(a, pack, q, s)
    hit_pack = fp8_mm.lookup_moe_post_ln_pack(a)
    assert hit_pack is not None and hit_pack == (pack, q, s)
    assert fp8_mm.lookup_moe_post_ln_pack(a[:2]) is None
    fp8_mm.unregister_moe_post_ln_pack(a)
    assert fp8_mm.lookup_moe_post_ln_pack(a) is None


def test_small_m_fp8_dispatch_gates(monkeypatch):
    fp8_mm.clear_activation_prequant()
    gemv_calls = []
    bf16_gemv_calls = []
    quant_calls = []

    fake_ixf = SimpleNamespace(
        fp8_per_token_dynamic_scaled_nt_v2=lambda a: (
            quant_calls.append(tuple(a.shape)),
            (
                torch.empty((a.shape[0], a.shape[1]), dtype=torch.float8_e4m3fn),
                torch.ones((a.shape[0],), dtype=torch.float32),
                int(a.shape[0]),
            ),
        )[1],
        fp8_per_channel_gemv=lambda a, b, sa, sb, out, **kw: (
            gemv_calls.append((tuple(a.shape), tuple(b.shape), kw)),
            out.fill_(2.0),
        ),
        per_channel_gemv_bf16_fp8_bf16=lambda a, b, sb, out: (
            bf16_gemv_calls.append((tuple(a.shape), tuple(b.shape))),
            out.fill_(5.0),
        ),
    )
    monkeypatch.setattr(fp8_mm, "_nt_v2_gemv_ready", lambda _: True)

    # 1) Large-K (> 8192) bypasses nt_v2 -> returns None so caller uses q+mm.
    a_lk = torch.zeros((4, 12288), dtype=torch.bfloat16)
    b_lk = torch.zeros((128, 12288), dtype=torch.float8_e4m3fn)
    bs_lk = torch.ones((128,), dtype=torch.float32)
    assert (
        fp8_mm._apply_fp8_per_channel_gemv_nt_v2(
            a_lk, b_lk, bs_lk, out_dtype=torch.bfloat16, ixfops=fake_ixf
        )
        is None
    )

    # 2) M == 6 on non-wide-N bypasses nt_v2 -> returns None.
    a_m6 = torch.zeros((6, 2048), dtype=torch.bfloat16)
    b_m6 = torch.zeros((1024, 2048), dtype=torch.float8_e4m3fn)
    bs_m6 = torch.ones((1024,), dtype=torch.float32)
    assert (
        fp8_mm._apply_fp8_per_channel_gemv_nt_v2(
            a_m6, b_m6, bs_m6, out_dtype=torch.bfloat16, ixfops=fake_ixf
        )
        is None
    )

    # 3) Cached nt_v2 skips quant and invokes fp8_per_channel_gemv directly (even at M=6).
    q_cached = torch.zeros((8, 2048), dtype=torch.float8_e4m3fn)
    s_cached = torch.ones((8,), dtype=torch.float32)
    fp8_mm.register_activation_prequant_nt_v2(a_m6, q_cached, s_cached, 6)
    try:
        out = fp8_mm._apply_fp8_per_channel_gemv_nt_v2(
            a_m6, b_m6, bs_m6, out_dtype=torch.bfloat16, ixfops=fake_ixf
        )
    finally:
        fp8_mm.unregister_activation_prequant_nt_v2(a_m6)
    assert out is not None and out.shape == (6, 1024)
    assert len(quant_calls) == 0
    assert len(gemv_calls) == 1
