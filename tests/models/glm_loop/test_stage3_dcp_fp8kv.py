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

from tests.conftest import requires_corex30
from vllm_iluvatar.models.glm_loop.attention import (
    GlmLoopLaterCycleSparseMLA,
    GlmLoopSparseMLA,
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
    later = GlmLoopLaterCycleSparseMLA(
        vcfg, tcfg, "model.layers.54.self_attn.attn", src
    )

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
    out_full, lse_full = _ref(
        torch.cat([k_a, k_b], dim=1), torch.cat([v_a, v_b], dim=1)
    )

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


class _FakeDcpGroup:
    """Two-rank DCP group stub for single-process TP8/TP16 + DCP=2 regression tests."""

    def __init__(self, world_size: int = 2, rank: int = 0) -> None:
        self.world_size = world_size
        self.rank = rank

    def all_gather(self, tensor: torch.Tensor, dim: int = 0) -> torch.Tensor:
        return torch.cat([tensor] * self.world_size, dim=dim)

    def reduce_scatter(self, tensor: torch.Tensor, dim: int = 0) -> torch.Tensor:
        chunks = tensor.chunk(self.world_size, dim=dim)
        return sum(chunks)


@pytest.mark.parametrize("h_local", [8, 4])
def test_later_cycle_dcp2_bf16_pads_bank_b_query_heads(monkeypatch, h_local):
    """TP8 (h_local=8) and TP16 (h_local=4) with DCP=2, PCP=1, BF16 KV must pad
    Bank B's local query heads to 16 for ixattn and slice output back to h_local."""
    from vllm_iluvatar.models.glm_loop import attention as glm_attn

    tcfg = _dummy_text_config(loop_kv_cache_swa=True, loop_swa_window=4)
    vcfg = _dummy_vllm_config(cache_dtype="auto", dcp_size=2, hf_text_config=tcfg)
    tokens, total_tokens = 3, 4
    topk = 4
    topk_buf = torch.tensor(
        [[0, 1, -1, -1], [0, 1, 2, -1], [1, 2, -1, -1], [-1, -1, -1, -1]],
        dtype=torch.int32,
    )
    src = glm_attn.GlmLoopSparseMLA(
        vcfg, tcfg, "model.layers.26.self_attn.attn", topk_buf
    )
    later = glm_attn.GlmLoopLaterCycleSparseMLA(
        vcfg, tcfg, "model.layers.54.self_attn.attn", src
    )
    assert src.use_fp8_kv is False and later.use_fp8_kv is False

    # Allocate small BF16 KV caches [num_blocks=2, block_size=16, 576]
    src.kv_cache = torch.zeros((2, 16, 576), dtype=torch.bfloat16)
    later.kv_cache = torch.zeros((2, 16, 576), dtype=torch.bfloat16)

    q_nope = torch.randn((total_tokens, h_local, 512), dtype=torch.bfloat16)
    q_pe = torch.randn((total_tokens, h_local, 64), dtype=torch.bfloat16)
    c = torch.zeros((total_tokens, 512), dtype=torch.bfloat16)
    pe = torch.zeros((total_tokens, 64), dtype=torch.bfloat16)

    md_base = dict(
        num_actual_tokens=tokens,
        block_size=16,
        dcp_world_size=2,
        dcp_rank=0,
        pcp_world_size=1,
        num_decode_tokens=tokens,
        num_prefills=0,
        slot_mapping=torch.arange(total_tokens, dtype=torch.int64),
        block_table=torch.tensor([[0, 1], [0, 1], [0, 1]], dtype=torch.int32),
        seq_lens=torch.tensor([3, 4, 5], dtype=torch.int32),
        query_start_loc=torch.tensor([0, 1, 2, 3], dtype=torch.int32),
        req_id_per_token=torch.tensor([0, 1, 2], dtype=torch.int32),
    )
    source_md = SimpleNamespace(**md_base)
    later_md = SimpleNamespace(**{**md_base, "dcp_world_size": 1})
    metadata = {src.prefix: source_md, later.prefix: later_md}
    step = glm_attn.GlmLoopAttentionStep(rope=None)

    seen_q: list[torch.Tensor] = []

    def _strict_ixattn(
        q,
        kv_rows,
        indices,
        lengths,
        scale,
        *,
        return_lse=False,
        q_scale=None,
        kv_scale=None,
        union_group_size=1,
    ):
        assert q.dtype == torch.bfloat16
        assert q.shape[-1] == 576
        # ixattn 576-dim BF16 kernel strictly accepts only 16, 32, or 64 query heads.
        assert q.shape[1] in (16, 32, 64), (
            f"unpadded head count passed to ixattn: {q.shape}"
        )
        seen_q.append(q.detach().clone())
        # Distinct per-head values to verify Bank A/B head slicing & merge.
        head_vals = torch.arange(q.shape[1], dtype=torch.bfloat16).view(1, -1, 1)
        out = head_vals.expand(q.shape[0], q.shape[1], 512).contiguous()
        lse = torch.zeros((q.shape[1], q.shape[0]), dtype=torch.float32)
        return (out, lse) if return_lse else out

    monkeypatch.setattr(
        glm_attn, "get_dcp_group", lambda: _FakeDcpGroup(world_size=2, rank=0)
    )
    monkeypatch.setattr(
        later, "_insert_and_pack_local", lambda *a, **k: (None, None, q_pe[:tokens])
    )
    monkeypatch.setattr(
        src,
        "_prefix_indices",
        lambda md, tok, st, stride: (
            torch.zeros((tok, topk), dtype=torch.int32),
            torch.full((tok,), 2, dtype=torch.int32),
        ),
    )
    monkeypatch.setattr(
        later,
        "_window_indices",
        lambda md, tok, st, stride: (
            torch.zeros((tok, 4), dtype=torch.int32),
            torch.full((tok,), 2, dtype=torch.int32),
        ),
    )

    def _cpu_correct_dcp_for_rs(out_a, lses, dcp_rank, h_local, need_lse=False):
        # Pure-PyTorch equivalent for CPU-only test execution.
        # lses: [dcp_size, h_valid, tokens] in base-2 log scale.
        dcp_size = lses.shape[0]
        lse_max = lses.max(dim=0).values
        weights = torch.exp2(lses - lse_max.unsqueeze(0))
        sum_w = weights.sum(dim=0).clamp_min(1e-30)
        lse_global = lse_max + torch.log2(sum_w)
        factor = (weights[dcp_rank] / sum_w).T.unsqueeze(-1).to(out_a.dtype)
        corrected = out_a * factor
        out_rs = (
            corrected.view(out_a.shape[0], dcp_size, h_local, out_a.shape[-1])
            .permute(1, 0, 2, 3)
            .contiguous()
        )
        if need_lse:
            lse_local = lse_global[dcp_rank * h_local : (dcp_rank + 1) * h_local]
            return out_rs, lse_local
        return out_rs, None

    monkeypatch.setattr(glm_attn, "_ixattn_sparse_available", lambda: True)
    monkeypatch.setattr(glm_attn, "_attend_ixattn", _strict_ixattn)
    monkeypatch.setattr(
        glm_attn, "correct_dcp_out_for_reduce_scatter", _cpu_correct_dcp_for_rs
    )

    out = later._forward_cuda(q_nope, q_pe, c, pe, later_md, metadata, step)

    assert len(seen_q) == 2
    q_bank_a, q_bank_b = seen_q
    assert q_bank_a.shape == (tokens, 16, 576)
    assert q_bank_b.shape == (tokens, 16, 576)
    expected_local = torch.cat((q_nope[:tokens], q_pe[:tokens]), dim=-1)
    assert torch.equal(q_bank_b[:, :h_local], expected_local)
    assert torch.equal(q_bank_b[:, h_local:], torch.zeros_like(q_bank_b[:, h_local:]))

    # Output must be sliced back to h_local heads and zero-padded to total_tokens.
    assert out.shape == (total_tokens, h_local, 512)
    assert out.dtype == torch.bfloat16
    assert torch.equal(out[tokens:], torch.zeros_like(out[tokens:]))
    assert torch.isfinite(out).all()


@requires_corex30
@pytest.mark.parametrize("h_local", [8, 4])
def test_later_cycle_dcp2_bf16_real_ixattn_cuda(monkeypatch, h_local):
    """Real ivcore30 GPU regression: TP8 (h_local=8) and TP16 (h_local=4) with DCP=2,
    BF16 576-dim KV execute both Bank A and Bank B through real ixattn without head-count errors."""
    from vllm_iluvatar.models.glm_loop import attention as glm_attn

    torch.manual_seed(7)
    dev = torch.device("cuda")
    tcfg = _dummy_text_config(loop_kv_cache_swa=True, loop_swa_window=4)
    vcfg = _dummy_vllm_config(cache_dtype="auto", dcp_size=2, hf_text_config=tcfg)
    tokens, total_tokens = 2, 3
    topk_buf = torch.tensor(
        [[0, 1, -1, -1], [0, 1, 2, -1], [-1, -1, -1, -1]],
        dtype=torch.int32,
        device=dev,
    )
    src = glm_attn.GlmLoopSparseMLA(
        vcfg, tcfg, "model.layers.26.self_attn.attn", topk_buf
    )
    later = glm_attn.GlmLoopLaterCycleSparseMLA(
        vcfg, tcfg, "model.layers.54.self_attn.attn", src
    )
    src.kv_cache = torch.randn((2, 16, 576), dtype=torch.bfloat16, device=dev) * 0.1
    later.kv_cache = torch.randn((2, 16, 576), dtype=torch.bfloat16, device=dev) * 0.1
    later.window_offsets = later.window_offsets.to(dev)

    q_nope = (
        torch.randn((total_tokens, h_local, 512), dtype=torch.bfloat16, device=dev)
        * 0.1
    )
    q_pe = (
        torch.randn((total_tokens, h_local, 64), dtype=torch.bfloat16, device=dev) * 0.1
    )
    c = torch.zeros((total_tokens, 512), dtype=torch.bfloat16, device=dev)
    pe = torch.zeros((total_tokens, 64), dtype=torch.bfloat16, device=dev)

    md_base = dict(
        num_actual_tokens=tokens,
        block_size=16,
        dcp_world_size=2,
        dcp_rank=0,
        pcp_world_size=1,
        num_decode_tokens=tokens,
        num_prefills=0,
        slot_mapping=torch.arange(total_tokens, dtype=torch.int64, device=dev),
        block_table=torch.tensor([[0, 1], [0, 1]], dtype=torch.int32, device=dev),
        seq_lens=torch.tensor([3, 4], dtype=torch.int32, device=dev),
        query_start_loc=torch.tensor([0, 1, 2], dtype=torch.int32, device=dev),
        req_id_per_token=torch.tensor([0, 1], dtype=torch.int32, device=dev),
    )
    source_md = SimpleNamespace(**md_base)
    later_md = SimpleNamespace(**{**md_base, "dcp_world_size": 1})
    metadata = {src.prefix: source_md, later.prefix: later_md}
    step = glm_attn.GlmLoopAttentionStep(rope=None)

    monkeypatch.setattr(
        glm_attn, "get_dcp_group", lambda: _FakeDcpGroup(world_size=2, rank=0)
    )
    monkeypatch.setattr(
        later, "_insert_and_pack_local", lambda *a, **k: (None, None, q_pe[:tokens])
    )
    monkeypatch.setattr(
        src,
        "_prefix_indices",
        lambda md, tok, st, stride: (
            torch.tensor(
                [[0, 1, -1, -1], [0, 1, 2, -1]], dtype=torch.int32, device=dev
            ),
            torch.tensor([2, 3], dtype=torch.int32, device=dev),
        ),
    )
    monkeypatch.setattr(
        later,
        "_window_indices",
        lambda md, tok, st, stride: (
            torch.tensor(
                [[0, 1, -1, -1], [1, 2, -1, -1]], dtype=torch.int32, device=dev
            ),
            torch.tensor([2, 2], dtype=torch.int32, device=dev),
        ),
    )

    out = later._forward_cuda(q_nope, q_pe, c, pe, later_md, metadata, step)
    assert out.shape == (total_tokens, h_local, 512)
    assert out.dtype == torch.bfloat16
    assert torch.isfinite(out).all()
    assert torch.equal(out[tokens:], torch.zeros_like(out[tokens:]))
