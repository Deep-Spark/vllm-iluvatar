# SPDX-License-Identifier: Apache-2.0
"""Unit & BI-V150S GPU contract tests for Stage 4 Prefill Indexer (prefill_indexer_501)."""

from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch


def _has_dsv41_indexer() -> bool:
    if not torch.cuda.is_available():
        return False
    try:
        from vllm_iluvatar.ilu_util.arch import is_ivcore11

        if not is_ivcore11():
            return False
        import ixformer.inference.functions  # noqa: F401
        from dsv41_kernels.ivcore11 import sparse_indexer  # noqa: F401

        return True
    except Exception:
        return False


def test_prefill_indexer_role_dispatch_and_shape_windows(monkeypatch):
    from vllm_iluvatar.ilu_util import arch
    from vllm_iluvatar.models.deepseek_v41.perf.ivcore11.config import (
        DSV41_PREFILL_INDEXER_OPT_ENV,
        resolve_indexer_role_backend,
    )

    monkeypatch.setattr(arch, "is_ivcore11", lambda: True)
    monkeypatch.setenv("VLLM_ILU_DSV41_PERF", "1")
    monkeypatch.delenv(DSV41_PREFILL_INDEXER_OPT_ENV, raising=False)

    hf_cfg = SimpleNamespace(
        n_routed_experts=384,
        num_experts_per_tok=6,
        hidden_size=5120,
        moe_intermediate_size=2304,
        n_shared_experts=1,
        swiglu_limit=10,
        num_hidden_layers=40,
    )
    p_cfg = SimpleNamespace(
        kv_transfer_config=SimpleNamespace(kv_role="kv_producer"),
        parallel_config=SimpleNamespace(
            tensor_parallel_size=1,
            pipeline_parallel_size=8,
            data_parallel_size=1,
            enable_expert_parallel=True,
            use_ubatching=False,
            enable_eplb=False,
        ),
        model_config=SimpleNamespace(hf_config=hf_cfg),
    )
    assert (
        resolve_indexer_role_backend(
            p_cfg, "language_model.model.layers.2.attn", hf_cfg
        )
        == "prefill_indexer_501"
    )
    monkeypatch.setenv(DSV41_PREFILL_INDEXER_OPT_ENV, "0")
    assert (
        resolve_indexer_role_backend(
            p_cfg, "language_model.model.layers.2.attn", hf_cfg
        )
        == "ixformer_split_int8"
    )


@pytest.mark.skipif(
    not _has_dsv41_indexer(), reason="Requires BI-V150S CUDA + dsv41_ops + ixformer"
)
@torch.inference_mode()
def test_prefill_indexer_501_gpu_chains_and_multi_chunk(monkeypatch, tmp_path):
    from vllm.forward_context import override_forward_context

    from vllm_iluvatar.model_executor.layers.sparse_attn_indexer import (
        ilu_sparse_attn_indexer,
    )
    from vllm_iluvatar.models.deepseek_v41.perf.ivcore11.prefill_indexer_501 import (
        _should_use_dsv41_plain_prefill,
        ilu_dsv41_prefill_indexer_501,
    )
    from vllm_iluvatar.v1.attention.backends.mla.ilu_indexer import (
        IluDeepseekV32IndexerMetadata,
        IluDeepseekV32IndexerPrefillChunkMetadata,
        IluDeepseekV32IndexerPrefillMetadata,
    )

    assert _should_use_dsv41_plain_prefill(64, 2048) is True
    assert _should_use_dsv41_plain_prefill(256, 4096) is False
    assert _should_use_dsv41_plain_prefill(4096, 4096) is True
    assert _should_use_dsv41_plain_prefill(1024, 16384) is True
    assert _should_use_dsv41_plain_prefill(1536, 40960) is True
    assert _should_use_dsv41_plain_prefill(768, 81920) is True
    assert _should_use_dsv41_plain_prefill(384, 163840) is True

    monkeypatch.setenv("VLLM_ILU_DSV41_PREFILL_ATTEST_DIR", str(tmp_path))
    monkeypatch.setenv("VLLM_ILU_V41_INDEXER_KV_DTYPE", "int8")

    H, D, TOPK, BS = 32, 128, 512, 64
    torch.manual_seed(20261206)

    # Allocate aligned split-INT8 paged cache supporting up to 40,960 states
    max_states = 40960
    pages = max_states // BS + 4
    kv_vals = torch.randint(
        -30, 31, (pages, BS, D), device="cuda", dtype=torch.int8
    ).view(torch.uint8)
    kv_scales = (
        torch.rand((pages, BS), device="cuda", dtype=torch.float32) * 0.005 + 0.001
    ).contiguous()

    def make_chunk(token_start: int, rows: int, kv_len: int):
        bt_cols = (kv_len + BS - 1) // BS
        block_table = torch.arange(
            1, 1 + bt_cols, device="cuda", dtype=torch.int32
        ).unsqueeze(0)
        cq = torch.tensor([0, rows], device="cuda", dtype=torch.int32)
        ck = torch.tensor([0, kv_len], device="cuda", dtype=torch.int32)
        ks = torch.zeros((rows,), device="cuda", dtype=torch.int32)
        ke = torch.clamp(
            torch.arange(
                kv_len - rows + 1, kv_len + 1, device="cuda", dtype=torch.int32
            ),
            min=1,
            max=kv_len,
        )
        # Exercise partial causal visibility (< TOPK) on first rows when rows == kv_len
        return IluDeepseekV32IndexerPrefillChunkMetadata(
            cu_seqlens_q=cq,
            cu_seq_lens=ck,
            cu_seqlen_ks=ks,
            cu_seqlen_ke=ke,
            valid_lens=ke - ks,
            token_to_seq=torch.zeros((rows,), device="cuda", dtype=torch.int32),
            total_seq_lens=kv_len,
            num_reqs=1,
            max_q_len=rows,
            max_kv_len=kv_len,
            max_context_len=kv_len,
            block_table=block_table,
            token_start=token_start,
            token_end=token_start + rows,
        )

    # 1. Multi-chunk plain prefill combining stock-window chunk (256, 4096) + dsv41 chunk (1024, 16384)
    c0 = make_chunk(0, 256, 4096)
    c1 = make_chunk(256, 1024, 16384)
    total_rows = 256 + 1024
    md_plain = IluDeepseekV32IndexerMetadata(
        seq_lens=torch.tensor([4096, 16384], device="cuda", dtype=torch.int32),
        num_reqs=2,
        max_query_len=1024,
        max_seq_len=16384,
        num_actual_tokens=total_rows,
        num_decode_tokens=0,
        num_decodes=0,
        num_prefills=2,
        num_prefill_tokens=total_rows,
        slot_mapping=torch.full((total_rows,), -1, device="cuda", dtype=torch.int64),
        prefill=IluDeepseekV32IndexerPrefillMetadata(chunks=[c0, c1]),
        decode=None,
    )
    prefix = "model.layers.2.attn.indexer.k_cache"
    cache_layer = SimpleNamespace(split_indexer=True, kv_cache_scales=kv_scales)
    ctx = SimpleNamespace(
        attn_metadata={prefix: md_plain},
        no_compile_layers={prefix: cache_layer},
    )

    q_raw = torch.empty((total_rows + 8, H, D), device="cuda", dtype=torch.int8)
    q_i8 = q_raw[:total_rows]
    q_i8.copy_(
        torch.randint(-40, 41, (total_rows, H, D), device="cuda", dtype=torch.int8)
    )
    w_f32 = (
        torch.rand((total_rows, H), device="cuda", dtype=torch.float32) * 0.02
    ).contiguous()
    hidden = torch.zeros((total_rows, 16), device="cuda", dtype=torch.bfloat16)

    out_ref = torch.full((total_rows, TOPK), -99, device="cuda", dtype=torch.int32)
    out_cnd = torch.full((total_rows, TOPK), -99, device="cuda", dtype=torch.int32)

    with override_forward_context(ctx):
        ilu_sparse_attn_indexer(
            hidden,
            prefix,
            kv_vals,
            q_i8,
            None,
            w_f32,
            TOPK,
            D,
            max_states,
            max_states,
            out_ref,
            skip_k_cache_insert=True,
        )
        ilu_dsv41_prefill_indexer_501(
            hidden,
            prefix,
            kv_vals,
            q_i8,
            None,
            w_f32,
            TOPK,
            D,
            max_states,
            max_states,
            out_cnd,
            skip_k_cache_insert=True,
        )

    # Chunk 0 (stock window) must be 100% bitwise identical; Chunk 1 (dsv41_ops)
    # must select the exact same top-k BF16 value multiset and all strictly-above-
    # threshold indices (deterministic tie-break order on equal BF16 boundary
    # values differs between 1024-thread shortlist and 256-thread scan).
    assert torch.equal(out_cnd[:256], out_ref[:256])
    from dsv41_kernels.ivcore11 import sparse_indexer as dsv41_idx

    logits_c1 = torch.empty((1024, 16384), device="cuda", dtype=torch.bfloat16)
    dsv41_idx.dsa_indexer_mqa_logits_split(
        q_i8[256:].contiguous(),
        c1.cu_seqlens_q,
        c1.cu_seq_lens,
        kv_vals,
        kv_scales,
        c1.block_table,
        w_f32[256:].contiguous(),
        max_q_len=c1.max_q_len,
        max_kv_len=c1.max_kv_len,
        valid_lens=c1.valid_lens,
        logits=logits_c1,
    )
    for r in range(32):
        ref_vals = logits_c1[r, out_ref[256 + r].long()].sort(descending=True).values
        cnd_vals = logits_c1[r, out_cnd[256 + r].long()].sort(descending=True).values
        assert torch.equal(cnd_vals, ref_vals), f"row {r} topk value multiset mismatch"
        thresh = ref_vals[-1]
        ref_strict = {
            idx for idx in out_ref[256 + r].tolist() if logits_c1[r, idx] > thresh
        }
        cnd_strict = {
            idx for idx in out_cnd[256 + r].tolist() if logits_c1[r, idx] > thresh
        }
        assert cnd_strict == ref_strict, f"row {r} strictly-greater index mismatch"
    overlap_c1 = sum(
        len(set(out_ref[256 + r].tolist()) & set(out_cnd[256 + r].tolist()))
        for r in range(32)
    ) / (32 * TOPK)
    assert overlap_c1 >= 0.990, overlap_c1

    # 2. L20 shortlist writer + L24 consumer (both dense <=32K and group8 >32K at 40,960)
    for kv_len in (16384, 40960):
        rows = 128
        ch = make_chunk(0, rows, kv_len)
        md_cand = IluDeepseekV32IndexerMetadata(
            seq_lens=torch.tensor([kv_len], device="cuda", dtype=torch.int32),
            num_reqs=1,
            max_query_len=rows,
            max_seq_len=kv_len,
            num_actual_tokens=rows,
            num_decode_tokens=0,
            num_decodes=0,
            num_prefills=1,
            num_prefill_tokens=rows,
            slot_mapping=torch.full((rows,), -1, device="cuda", dtype=torch.int64),
            prefill=IluDeepseekV32IndexerPrefillMetadata(chunks=[ch]),
            decode=None,
        )
        ctx_cand = SimpleNamespace(
            attn_metadata={prefix: md_cand},
            no_compile_layers={prefix: cache_layer},
        )
        q_s = q_i8[:rows].contiguous()
        w_s = w_f32[:rows].contiguous()
        h_s = hidden[:rows]
        cand_ref = torch.full((rows, 2048), -1, device="cuda", dtype=torch.int32)
        cand_cnd = torch.full((rows, 2048), -1, device="cuda", dtype=torch.int32)
        o_w_ref = torch.full((rows, TOPK), -1, device="cuda", dtype=torch.int32)
        o_w_cnd = torch.full((rows, TOPK), -1, device="cuda", dtype=torch.int32)
        o_c_ref = torch.full((rows, TOPK), -1, device="cuda", dtype=torch.int32)
        o_c_cnd = torch.full((rows, TOPK), -1, device="cuda", dtype=torch.int32)

        with override_forward_context(ctx_cand):
            ilu_sparse_attn_indexer(
                h_s,
                prefix,
                kv_vals,
                q_s,
                None,
                w_s,
                TOPK,
                D,
                max_states,
                max_states,
                o_w_ref,
                skip_k_cache_insert=True,
                candidate_blocks=cand_ref,
                candidate_block_size=8,
                candidate_write=True,
            )
            ilu_dsv41_prefill_indexer_501(
                h_s,
                prefix,
                kv_vals,
                q_s,
                None,
                w_s,
                TOPK,
                D,
                max_states,
                max_states,
                o_w_cnd,
                skip_k_cache_insert=True,
                candidate_blocks=cand_cnd,
                candidate_block_size=8,
                candidate_write=True,
            )
            # Use identical candidate_blocks input to compare consumer stage directly
            ilu_sparse_attn_indexer(
                h_s,
                prefix,
                kv_vals,
                q_s,
                None,
                w_s,
                TOPK,
                D,
                max_states,
                max_states,
                o_c_ref,
                skip_k_cache_insert=True,
                candidate_blocks=cand_cnd,
                candidate_block_size=8,
                candidate_write=False,
            )
            ilu_dsv41_prefill_indexer_501(
                h_s,
                prefix,
                kv_vals,
                q_s,
                None,
                w_s,
                TOPK,
                D,
                max_states,
                max_states,
                o_c_cnd,
                skip_k_cache_insert=True,
                candidate_blocks=cand_cnd,
                candidate_block_size=8,
                candidate_write=False,
            )

        ov_w = sum(
            len(set(o_w_ref[r].tolist()) & set(o_w_cnd[r].tolist())) for r in range(16)
        ) / (16 * TOPK)
        ov_c = sum(
            len(set(o_c_ref[r].tolist()) & set(o_c_cnd[r].tolist())) for r in range(16)
        ) / (16 * TOPK)
        assert ov_w >= 0.990, (kv_len, ov_w)
        assert ov_c >= 0.985, (kv_len, ov_c)
        assert ((o_c_cnd >= 0) & (o_c_cnd < kv_len)).all()

    assert list(tmp_path.glob("prefill-indexer-*.json"))
