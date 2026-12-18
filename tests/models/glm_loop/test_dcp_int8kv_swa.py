# SPDX-License-Identifier: Apache-2.0
"""Unit tests for GLM-5.4 TP16xEP16xDCP=2/4 with INT8 KV, INT8 Indexer, and Cycle-1 SWA."""

from __future__ import annotations

import math
from types import SimpleNamespace

import pytest
import torch
from vllm.v1.kv_cache_interface import MLAAttentionSpec, SlidingWindowMLASpec

from tests.conftest import requires_cuda
from vllm_iluvatar.models.glm_loop.attention import (
    GlmLoopIndexerCache,
    GlmLoopLaterCycleSparseMLA,
    GlmLoopSparseMLA,
    merge_banks_with_lse,
)
from vllm_iluvatar.models.glm_loop.kernels import (
    correct_dcp_out_for_reduce_scatter,
    correct_dcp_out_inplace,
)


def _dummy_vllm_config(
    *,
    cache_dtype: str = "auto",
    block_size: int = 64,
    dcp_size: int = 2,
    hf_text_config=None,
):
    return SimpleNamespace(
        cache_config=SimpleNamespace(cache_dtype=cache_dtype, block_size=block_size),
        compilation_config=SimpleNamespace(static_forward_context={}),
        parallel_config=SimpleNamespace(decode_context_parallel_size=dcp_size),
        model_config=SimpleNamespace(hf_text_config=hf_text_config),
    )


def _dummy_text_config(loop_kv_cache_swa: bool = True, loop_swa_window: int = 128):
    return SimpleNamespace(
        kv_lora_rank=512,
        qk_nope_head_dim=192,
        qk_rope_head_dim=64,
        index_head_dim=128,
        index_n_heads=32,
        loop_kv_cache_swa=loop_kv_cache_swa,
        loop_swa_window=loop_swa_window,
    )


@pytest.mark.parametrize("dcp_size", [1, 2, 4])
def test_glm_loop_int8_kv_and_indexer_specs_dcp(
    monkeypatch, default_vllm_config, dcp_size
):
    monkeypatch.setenv("VLLM_ILU_GLM_DSA_INT8_KV", "1")
    monkeypatch.setenv("VLLM_ILU_INDEXER_KV_DTYPE", "int8")
    tcfg = _dummy_text_config(loop_kv_cache_swa=True, loop_swa_window=128)
    vcfg = _dummy_vllm_config(
        cache_dtype="auto", block_size=64, dcp_size=dcp_size, hf_text_config=tcfg
    )
    buf = torch.full((16, 64), -1, dtype=torch.int32)

    src = GlmLoopSparseMLA(vcfg, tcfg, "model.layers.26.self_attn.attn", buf)
    later = GlmLoopLaterCycleSparseMLA(
        vcfg, tcfg, "model.layers.54.self_attn.attn", src
    )
    idx_cache = GlmLoopIndexerCache(
        132, torch.uint8, "model.layers.26.self_attn.indexer.k_cache", vcfg.cache_config
    )

    src_spec = src.get_kv_cache_spec(vcfg)
    later_spec = later.get_kv_cache_spec(vcfg)
    idx_spec = idx_cache.get_kv_cache_spec(vcfg)

    assert isinstance(src_spec, MLAAttentionSpec)
    assert src_spec.head_size == 624
    assert src_spec.dtype == torch.uint8
    assert src_spec.dcp_sharded is True

    assert isinstance(later_spec, SlidingWindowMLASpec)
    assert later_spec.sliding_window == 128
    assert later_spec.head_size == 624
    assert later_spec.dtype == torch.uint8
    assert later_spec.dcp_sharded is False

    assert idx_spec.head_size == 132
    assert idx_spec.dtype == torch.uint8
    assert idx_spec.dcp_sharded is True


def test_gather_dcp_heads_query_reuses_q_packed_local(monkeypatch):
    monkeypatch.setenv("VLLM_ILU_GLM_DSA_INT8_KV", "1")
    tcfg = _dummy_text_config()
    vcfg = _dummy_vllm_config(dcp_size=2, hf_text_config=tcfg)
    buf = torch.full((8, 64), -1, dtype=torch.int32)
    layer = GlmLoopSparseMLA(vcfg, tcfg, "model.layers.0.self_attn.attn", buf)

    class _FakeGroup:
        def __init__(self):
            self.seen = None

        def all_gather(self, x, dim=1):
            self.seen = x
            return torch.cat([x, x], dim=dim)

    fake_group = _FakeGroup()
    monkeypatch.setattr(
        "vllm_iluvatar.models.glm_loop.attention.get_dcp_group", lambda: fake_group
    )
    monkeypatch.setattr(
        "vllm_iluvatar.models.glm_loop.attention._ixattn_sparse_available",
        lambda: False,
    )

    q_nope = torch.randn(4, 4, 512, dtype=torch.bfloat16)
    q_pe = torch.randn(4, 4, 64, dtype=torch.bfloat16)
    q_packed = torch.cat((q_nope, q_pe), dim=-1).contiguous()

    q_all, q_scale, h_all, q_loc, qs_loc = layer._gather_dcp_heads_query(
        q_nope, q_pe, dcp_size=2, q_packed_local=q_packed, q_scale_local=None
    )
    assert fake_group.seen is q_packed
    assert q_loc is q_packed
    assert q_scale is None and qs_loc is None
    assert h_all == 8
    assert q_all.shape == (4, 8, 576)


@requires_cuda
@pytest.mark.parametrize("dcp_size", [2, 4])
@pytest.mark.parametrize("tokens", [1, 4, 8, 16, 32])
def test_correct_dcp_out_for_reduce_scatter_parity(cuda_device, dcp_size, tokens):
    torch.manual_seed(17 + dcp_size * 100 + tokens)
    h_local = 4
    heads = dcp_size * h_local
    out = torch.randn((tokens, heads, 512), dtype=torch.bfloat16, device=cuda_device)
    lses = (
        torch.randn((dcp_size, heads, tokens), dtype=torch.float32, device=cuda_device)
        * 3.0
    )
    # Inject empty rank, all-empty row, NaN, and +inf guard edge cases
    lses[0, 0, 0] = -float("inf")
    lses[:, 1, 0] = -float("inf")
    lses[0, 2, 0] = float("nan")
    lses[1 % dcp_size, 3, 0] = float("inf")

    for rank in range(dcp_size):
        ref_out, ref_lse = correct_dcp_out_inplace(out.clone(), lses, rank)
        ref_rs = (
            ref_out.view(tokens, dcp_size, h_local, 512)
            .permute(1, 0, 2, 3)
            .contiguous()
        )
        ref_lse_loc = ref_lse[h_local * rank : h_local * (rank + 1)].contiguous()

        got_rs, got_lse_loc = correct_dcp_out_for_reduce_scatter(
            out, lses, rank, h_local, need_lse=True
        )
        assert torch.equal(got_rs, ref_rs)
        assert torch.allclose(got_lse_loc, ref_lse_loc, atol=1e-6, equal_nan=True)


@requires_cuda
@pytest.mark.parametrize("tokens", [1, 4, 8, 16, 32])
@pytest.mark.parametrize("inplace", [False, True])
def test_fused_merge_banks_with_lse_cuda_parity(cuda_device, tokens, inplace):
    torch.manual_seed(29 + tokens)
    oa = torch.randn((tokens, 4, 512), dtype=torch.bfloat16, device=cuda_device)
    ob = torch.randn((tokens, 4, 512), dtype=torch.bfloat16, device=cuda_device)
    la = torch.randn((4, tokens), dtype=torch.float32, device=cuda_device) * 3.0
    lb = torch.randn((4, tokens), dtype=torch.float32, device=cuda_device) * 3.0
    la[0, 0] = -float("inf")
    la[1, 0] = -float("inf")
    lb[1, 0] = -float("inf")

    ref_o, ref_l = merge_banks_with_lse(
        oa.cpu(), la.cpu(), ob.cpu(), lb.cpu(), inplace=False
    )
    got_o, got_l = merge_banks_with_lse(
        oa.clone(), la.clone(), ob, lb, inplace=inplace, need_lse=True
    )
    assert torch.allclose(got_o.cpu().float(), ref_o.float(), atol=2e-2, rtol=2e-2)
    assert torch.allclose(got_l.cpu(), ref_l, atol=1e-5)


@requires_cuda
@pytest.mark.parametrize("dcp_size", [2, 4])
@pytest.mark.parametrize("cp_interleave", [1, 4])
def test_unpack_dcp_topk_candidates_bf16_global_parity(
    cuda_device, dcp_size, cp_interleave
):
    import ixformer.inference.functions as ixfops

    from vllm_iluvatar.model_executor.layers.sparse_attn_indexer import (
        _gather_dcp_global_ids_kernel,
        _pack_dcp_topk_candidates_kernel,
        _unpack_dcp_topk_candidates_kernel,
    )

    torch.manual_seed(53 + dcp_size * 10 + cp_interleave)
    tokens, local_len, topk = 8, 1200, 512
    logits_list = [
        torch.randn((tokens, local_len), dtype=torch.bfloat16, device=cuda_device)
        for _ in range(dcp_size)
    ]
    ks = torch.zeros((tokens,), dtype=torch.int32, device=cuda_device)
    ke = torch.full((tokens,), local_len, dtype=torch.int32, device=cuda_device)
    ke[0] = 30  # short-context row with -1 padding
    ke[1] = 0  # empty row

    packed_list = []
    grid = (tokens, (topk + 127) // 128)
    for r in range(dcp_size):
        local_topk = torch.empty((tokens, topk), dtype=torch.int32, device=cuda_device)
        ixfops.dsa_update_topk_indices(logits_list[r], ks, ke, topk, local_topk)
        p = torch.empty((tokens, topk, 2), dtype=torch.int32, device=cuda_device)
        _pack_dcp_topk_candidates_kernel[grid](
            logits_list[r],
            logits_list[r].stride(0),
            local_topk,
            local_topk.stride(0),
            p,
            p.stride(0),
            topk,
            r,
            dcp_size,
            CP_INTERLEAVE=cp_interleave,
            BLOCK_K=128,
        )
        packed_list.append(p)

    gathered = torch.cat(packed_list, dim=0)
    total_k = dcp_size * topk
    scores_bf16 = torch.empty(
        (tokens, total_k), dtype=torch.bfloat16, device=cuda_device
    )
    ids_all = torch.empty((tokens, total_k), dtype=torch.int32, device=cuda_device)
    _unpack_dcp_topk_candidates_kernel[grid](
        gathered, scores_bf16, ids_all, tokens, topk, N_RANKS=dcp_size, BLOCK_K=128
    )

    sel_pos = torch.empty((tokens, topk), dtype=torch.int32, device=cuda_device)
    all_ke = torch.full((tokens,), total_k, dtype=torch.int32, device=cuda_device)
    ixfops.dsa_update_topk_indices(scores_bf16, ks, all_ke, topk, sel_pos)
    merged_ids = torch.empty((tokens, topk), dtype=torch.int32, device=cuda_device)
    _gather_dcp_global_ids_kernel[grid](
        ids_all,
        ids_all.stride(0),
        sel_pos,
        sel_pos.stride(0),
        merged_ids,
        merged_ids.stride(0),
        topk,
        BLOCK_K=128,
    )

    # Row 1 (empty) must be all -1; row 0 (30 per rank) must have exact 30*dcp_size valid ids
    assert torch.all(merged_ids[1] == -1)
    assert int((merged_ids[0] >= 0).sum().item()) == 30 * dcp_size
    # Check global score sum on dense rows matches torch.topk of concatenated global scores
    for row in range(2, tokens):
        got_ids = merged_ids[row].cpu().tolist()
        assert len(set(got_ids)) == topk and min(got_ids) >= 0
        # Build global score table to verify exact score sum
        all_scores = torch.cat([logits_list[r][row].float() for r in range(dcp_size)])
        ref_sum = torch.topk(all_scores, topk).values.sum().item()
        got_vals = []
        group = dcp_size * cp_interleave
        for gid in got_ids:
            if cp_interleave == 1:
                r = gid % dcp_size
                loc = gid // dcp_size
            else:
                blk = gid // group
                rem = gid % group
                r = rem // cp_interleave
                loc = blk * cp_interleave + (rem % cp_interleave)
            got_vals.append(logits_list[r][row, loc].float().item())
        assert math.isclose(sum(got_vals), ref_sum, rel_tol=1e-4, abs_tol=1e-2)


def test_decode_union_group_size_mtp5_env_gating(monkeypatch) -> None:
    """Verify MTP=5 Union-G6 gating (default auto, off override, ivcore30 guard)."""
    from types import SimpleNamespace

    from vllm_iluvatar.models.glm_loop import attention as glm_attn

    attn = object.__new__(glm_attn.GlmLoopSparseMLA)
    attn._mtp_num_spec = 5
    monkeypatch.setattr(glm_attn, "_ixattn_sparse_available", lambda: False)

    def _query(env_val: str | None, num_reqs: int, *, num_prefills: int = 0) -> int:
        if env_val is None:
            monkeypatch.delenv("VLLM_ILU_GLM_LOOP_UNION_G6", raising=False)
        else:
            monkeypatch.setenv("VLLM_ILU_GLM_LOOP_UNION_G6", env_val)
        tokens = num_reqs * 6
        md = SimpleNamespace(
            num_prefills=num_prefills,
            num_decode_tokens=tokens,
            num_decodes=num_reqs,
        )
        ctx = SimpleNamespace(
            batch_descriptor=SimpleNamespace(uniform=True, num_reqs=num_reqs)
        )
        monkeypatch.setattr(glm_attn, "get_forward_context", lambda: ctx)
        return attn._decode_union_group_size(md, tokens)

    # Default auto enables Union-G6 for C=1..8 on ivcore11.
    assert [_query(None, r) for r in (1, 2, 4, 8)] == [6, 6, 6, 6]
    assert [_query("off", r) for r in (1, 2, 4, 8)] == [1, 1, 1, 1]
    assert _query("on", 4, num_prefills=1) == 1

    # ivcore30 ixattn backend stays on group=1.
    monkeypatch.setattr(glm_attn, "_ixattn_sparse_available", lambda: True)
    assert _query("on", 4) == 1


@requires_cuda
def test_maybe_neutralize_empty_rows_native_elision_and_parity(
    monkeypatch, cuda_device
) -> None:
    """Native ivcore11 DSA kernels guarantee out=0/lse=-inf on empty rows so elision is exact."""
    import ixformer.inference.functions as ixf_ops

    from vllm_iluvatar.models.glm_loop import attention as glm_attn

    # 1. Verify _maybe_neutralize_empty_rows skips kernel on ivcore11 (native)
    monkeypatch.setattr(glm_attn, "_ixattn_sparse_available", lambda: False)
    called = []
    monkeypatch.setattr(
        glm_attn,
        "neutralize_empty_rows",
        lambda o, lse, lens: (called.append(True) or (o, lse)),
    )
    dummy_o = torch.zeros((6, 4, 512), dtype=torch.bfloat16, device=cuda_device)
    dummy_l = torch.full((4, 6), -torch.inf, dtype=torch.float32, device=cuda_device)
    dummy_lens = torch.zeros((6,), dtype=torch.int32, device=cuda_device)
    o_ret, l_ret = glm_attn._maybe_neutralize_empty_rows(dummy_o, dummy_l, dummy_lens)
    assert not called and o_ret is dummy_o and l_ret is dummy_l

    # 2. Verify native INT8 DSA Union-G6 and SWA-128 emit exact out=0 and lse=-inf on empty rows
    g = torch.Generator(device=cuda_device).manual_seed(202617)
    kv_i8 = torch.zeros((64, 64, 624), dtype=torch.uint8, device=cuda_device)
    c = (
        torch.randn((4096, 512), generator=g, dtype=torch.bfloat16, device=cuda_device)
        * 0.25
    )
    kpe = (
        torch.randn((4096, 64), generator=g, dtype=torch.bfloat16, device=cuda_device)
        * 0.25
    )
    ixf_ops.glm_dsa_quant_insert_int8(
        c, kpe, kv_i8, torch.arange(4096, dtype=torch.int64, device=cuda_device)
    )
    kv_flat = kv_i8.view(4096, 1, 624)
    scale = 1.0 / (576**0.5)

    for h_q, topk, ug in ((8, 2048, 6), (4, 128, 1)):
        q = (
            torch.randn(
                (6, h_q, 576), generator=g, dtype=torch.bfloat16, device=cuda_device
            )
            * 0.25
        )
        idx = torch.randint(
            0, 4096, (6, 1, topk), generator=g, dtype=torch.int32, device=cuda_device
        )
        tlen = torch.full((6,), min(topk, 1024), dtype=torch.int32, device=cuda_device)
        tlen[0] = 0
        tlen[5] = 0
        out, lse = ixf_ops.dsa_flash_mla_sparse_fwd_diff_kv(
            q,
            kv_flat,
            idx,
            scale,
            d_v=512,
            topk_length=tlen,
            return_lse=True,
            union_group_size=ug,
        )
        assert bool((out[0] == 0).all().item()) and bool((out[5] == 0).all().item())
        assert bool(torch.isneginf(lse[:, 0]).all().item()) and bool(
            torch.isneginf(lse[:, 5]).all().item()
        )
