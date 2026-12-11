# SPDX-License-Identifier: Apache-2.0
"""Stage 3 unit tests: 640B FP8 KV specs, SWA+DCP sharding, log2 dual-bank merge,
and DCP indexer length/span invariants.
"""

from __future__ import annotations

import math
from types import SimpleNamespace

import pytest
import torch

from vllm.v1.kv_cache_interface import MLAAttentionSpec, SlidingWindowMLASpec
from vllm_iluvatar.models.glm_loop.attention import (
    GlmLoopLaterCycleSparseMLA,
    GlmLoopSparseMLA,
    merge_banks,
    merge_banks_with_lse,
)
from vllm_iluvatar.v1.attention.backends.mla.ilu_indexer import (
    _dcp_local_lengths,
    kv_spans_from_batches,
    kv_spans_from_batches_device,
)


def _dummy_vllm_config(
    cache_dtype: str = "fp8",
    block_size: int = 64,
    dcp_size: int | None = None,
    hf_text_config=None,
):
    ns = SimpleNamespace(
        cache_config=SimpleNamespace(cache_dtype=cache_dtype, block_size=block_size),
        compilation_config=SimpleNamespace(static_forward_context={}),
    )
    if dcp_size is not None:
        ns.parallel_config = SimpleNamespace(decode_context_parallel_size=dcp_size)
    if hf_text_config is not None:
        ns.model_config = SimpleNamespace(hf_text_config=hf_text_config)
    return ns


def _dummy_text_config(loop_kv_cache_swa: bool = True, loop_swa_window: int = 128):
    return SimpleNamespace(
        kv_lora_rank=512,
        qk_nope_head_dim=192,
        qk_rope_head_dim=64,
        loop_kv_cache_swa=loop_kv_cache_swa,
        loop_swa_window=loop_swa_window,
    )


@pytest.mark.parametrize("cache_dtype", ["auto", "fp8"])
@pytest.mark.parametrize("use_swa", [False, True])
@pytest.mark.parametrize("dcp_size", [None, 1, 2])
def test_glm_loop_kv_cache_specs_fp8_swa_dcp(cache_dtype, use_swa, dcp_size):
    tcfg = _dummy_text_config(loop_kv_cache_swa=use_swa)
    vcfg = _dummy_vllm_config(
        cache_dtype=cache_dtype,
        dcp_size=dcp_size,
        hf_text_config=tcfg if dcp_size is not None else None,
    )
    buf = torch.full((16, 64), -1, dtype=torch.int32)

    src = GlmLoopSparseMLA(vcfg, tcfg, "model.layers.26.self_attn.attn", buf)
    later = GlmLoopLaterCycleSparseMLA(vcfg, tcfg, "model.layers.54.self_attn.attn", src)

    src_spec = src.get_kv_cache_spec(vcfg)
    later_spec = later.get_kv_cache_spec(vcfg)

    exp_head = 640 if cache_dtype == "fp8" else 576
    exp_dtype = torch.uint8 if cache_dtype == "fp8" else torch.bfloat16
    exp_dcp_sharded = (dcp_size is not None and dcp_size > 1) or use_swa

    assert isinstance(src_spec, MLAAttentionSpec)
    assert src_spec.head_size == exp_head
    assert src_spec.dtype == exp_dtype
    assert src_spec.dcp_sharded is exp_dcp_sharded

    if use_swa:
        assert isinstance(later_spec, SlidingWindowMLASpec)
        assert later_spec.sliding_window == 128
    else:
        assert isinstance(later_spec, MLAAttentionSpec)
    assert later_spec.head_size == exp_head
    assert later_spec.dtype == exp_dtype
    assert later_spec.dcp_sharded is False


def test_merge_banks_with_lse_exact_and_empty_edges():
    torch.manual_seed(0)
    t, h, d = 6, 8, 32
    q = torch.randn(t, h, d)
    k_a = torch.randn(t, 12, d)
    v_a = torch.randn(t, 12, d)
    k_b = torch.randn(t, 7, d)
    v_b = torch.randn(t, 7, d)
    scale = d**-0.5

    def _ref(k, v):
        s = torch.einsum("thd,tkd->thk", q, k) * scale
        lse_e = torch.logsumexp(s, dim=-1)
        p = (s - lse_e[..., None]).exp()
        out = torch.einsum("thk,tkd->thd", p, v)
        return out.to(torch.bfloat16), (lse_e.T * math.log2(math.e)).contiguous()

    out_a, lse_a = _ref(k_a, v_a)
    out_b, lse_b = _ref(k_b, v_b)
    out_full, lse_full = _ref(torch.cat([k_a, k_b], dim=1), torch.cat([v_a, v_b], dim=1))

    out_m, lse_m = merge_banks_with_lse(out_a, lse_a, out_b, lse_b)
    assert torch.allclose(out_m.float(), out_full.float(), atol=2e-2, rtol=2e-2)
    assert torch.allclose(lse_m, lse_full, atol=1e-4, rtol=1e-4)

    # Empty Bank A edge case (e.g., DCP rank has 0 local hits)
    empty_lse = torch.full_like(lse_a, -torch.inf)
    empty_out = torch.zeros_like(out_a)
    out_eb, lse_eb = merge_banks_with_lse(empty_out, empty_lse, out_b, lse_b)
    assert torch.allclose(out_eb.float(), out_b.float(), atol=1e-3)
    assert torch.allclose(lse_eb, lse_b, atol=1e-5)

    # Empty both edge case
    out_ee, lse_ee = merge_banks_with_lse(empty_out, empty_lse, empty_out, empty_lse)
    assert torch.all(out_ee == 0)
    assert torch.all(lse_ee == -torch.inf)


@pytest.mark.parametrize("dcp_size", [1, 2, 4])
@pytest.mark.parametrize("interleave", [1, 4])
def test_dcp_local_lengths_and_kv_spans_exact(dcp_size, interleave):
    lengths = torch.tensor([0, 1, 2, 3, 4, 5, 17, 64, 129, 1024], dtype=torch.int32)
    per_rank = [
        _dcp_local_lengths(lengths, dcp_size, r, interleave) for r in range(dcp_size)
    ]
    assert torch.equal(sum(per_rank), lengths)

    # Verify MTP next_n=4 decode per-token causal sums across DCP ranks
    qsl = torch.tensor([0, 4, 8, 9], dtype=torch.int32)
    seq_lens = torch.tensor([1, 17, 65], dtype=torch.int32)
    # Wait: first req has len 1 -> q_len must <= seq_len; use valid lens [4, 17, 65]
    seq_lens = torch.tensor([4, 17, 65], dtype=torch.int32)
    arange_p1 = torch.arange(1, 32, dtype=torch.int32)

    host_vis_sum = torch.zeros(9, dtype=torch.int32)
    dev_vis_sum = torch.zeros(9, dtype=torch.int32)
    for r in range(dcp_size):
        ks_h, ke_h = kv_spans_from_batches(
            qsl, seq_lens, torch.device("cpu"), 1, dcp_size, r, interleave
        )
        ks_d, ke_d = kv_spans_from_batches_device(
            qsl, seq_lens, arange_p1, 9, 1, dcp_size, r, interleave
        )
        assert torch.equal(ks_h, ks_d)
        assert torch.equal(ke_h, ke_d)
        host_vis_sum += ke_h - ks_h
        dev_vis_sum += ke_d - ks_d

    expected_global_vis = torch.tensor(
        [1, 2, 3, 4, 14, 15, 16, 17, 65], dtype=torch.int32
    )
    assert torch.equal(host_vis_sum, expected_global_vis)
    assert torch.equal(dev_vis_sum, expected_global_vis)
