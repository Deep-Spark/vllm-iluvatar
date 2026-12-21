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
        # Verify exact top-k BF16 value multiset and strictly-above-threshold indices
        # (deterministic tie-break order on equal BF16 boundary logits differs between
        # smallest-index 1-pass shortlist and thread-strided ixformer scan).
        logits_w = torch.empty((16, kv_len), device="cuda", dtype=torch.bfloat16)
        dsv41_idx.dsa_indexer_mqa_logits_split(
            q_s[:16].contiguous(),
            torch.tensor([0, 16], device="cuda", dtype=torch.int32),
            torch.tensor([0, kv_len], device="cuda", dtype=torch.int32),
            kv_vals,
            kv_scales,
            ch.block_table,
            w_s[:16].contiguous(),
            max_q_len=16,
            max_kv_len=kv_len,
            valid_lens=ch.valid_lens[:16].contiguous(),
            logits=logits_w,
        )
        for r in range(16):
            rv = logits_w[r, o_w_ref[r].long()].sort(descending=True).values
            cv = logits_w[r, o_w_cnd[r].long()].sort(descending=True).values
            assert torch.equal(cv, rv), (kv_len, r)
            threshold = rv[-1]
            r_gt = {idx for idx in o_w_ref[r].tolist() if logits_w[r, idx] > threshold}
            c_gt = {idx for idx in o_w_cnd[r].tolist() if logits_w[r, idx] > threshold}
            assert c_gt == r_gt, (kv_len, r)
        assert ov_w >= 0.985, (kv_len, ov_w)
        assert ov_c >= 0.985, (kv_len, ov_c)
        assert ((o_c_cnd >= 0) & (o_c_cnd < kv_len)).all()

    assert list(tmp_path.glob("prefill-indexer-*.json"))


@pytest.mark.skipif(
    not _has_dsv41_indexer(), reason="Requires BI-V150S CUDA + dsv41_ops + ixformer"
)
@torch.inference_mode()
def test_onepass_shortlist_topk_and_deep_kv_mqa_exactness():
    from dsv41_kernels.ivcore11 import sparse_indexer as dsv41_idx

    torch.manual_seed(20261216)
    TOPK = 512

    # 1. 1-pass SLB shortlist topk (n=65536 and n=131072): normal, causal small,
    #    all-constant fallback, and reject_neginf edge cases + determinism.
    for n in (65536, 131072):
        m = 64
        logits = torch.randn((m, n), device="cuda", dtype=torch.bfloat16)
        # Row 0: small causal cur_len <= SL_CAP (2048)
        # Row 1: cur_len <= TOPK (300)
        # Row 2: cur_len == 0
        # Row 3: all identical values (forces in-kernel exact radix4 fallback!)
        # Row 4: mostly -inf (< 512 finite values) for reject_neginf
        # Row 5: all -inf for reject_neginf
        logits[3].fill_(1.5)
        logits[4].fill_(float("-inf"))
        logits[4, 100:237] = torch.linspace(
            0.1, 10.0, 137, device="cuda", dtype=torch.bfloat16
        )
        logits[5].fill_(float("-inf"))

        ks = torch.zeros((m,), device="cuda", dtype=torch.int32)
        ke = torch.full((m,), n, device="cuda", dtype=torch.int32)
        ke[0] = 2048
        ke[1] = 300
        ke[2] = 0
        ke[6] = 10000  # mid causal cur_len > SL_CAP

        out1 = torch.full((m, TOPK), -99, device="cuda", dtype=torch.int32)
        out2 = torch.full((m, TOPK), -99, device="cuda", dtype=torch.int32)
        dsv41_idx.dsa_update_topk_indices(logits, ks, ke, TOPK, out1)
        dsv41_idx.dsa_update_topk_indices(logits, ks, ke, TOPK, out2)
        # Launch-to-launch determinism
        assert torch.equal(out1, out2), f"non-deterministic topk at n={n}"

        for r in (0, 1, 2, 3, 6, 7, 15, 63):
            context_len = int(ke[r].item())
            if context_len == 0:
                assert (out1[r] == -1).all()
            elif context_len <= TOPK:
                assert out1[r, :context_len].tolist() == list(range(context_len))
                assert (out1[r, context_len:] == -1).all()
            else:
                idx = out1[r].long()
                assert (idx >= 0).all() and (idx < context_len).all()
                assert idx.unique().numel() == TOPK, f"duplicate indices row {r}"
                ref_vals = logits[r, :context_len].float().topk(TOPK).values
                got_vals = logits[r, idx].float().sort(descending=True).values
                assert torch.equal(got_vals, ref_vals), f"value mismatch row {r} n={n}"

        # reject_neginf=True check on rows 4 & 5
        out_nf = torch.full((m, TOPK), -99, device="cuda", dtype=torch.int32)
        dsv41_idx.dsa_update_topk_indices(
            logits, ks, ke, TOPK, out_nf, reject_neginf=True
        )
        assert out_nf[4, :137].tolist() == list(range(100, 237))
        assert (out_nf[4, 137:] == -1).all()
        assert (out_nf[5] == -1).all()

    # 2. COAL64 epilogue + selective deep-KV PartitionN (Q=512, KV=131072):
    #    verify exact parity with reference math on sampled rows.
    Q, KV, H, D, BS = 512, 131072, 32, 128, 64
    pages = KV // BS
    q_i8 = torch.randint(-30, 31, (Q, H, D), device="cuda", dtype=torch.int8)
    w_f32 = (torch.rand((Q, H), device="cuda", dtype=torch.float32) * 0.02).contiguous()
    kv_vals = torch.randint(
        -30, 31, (pages, BS, D), device="cuda", dtype=torch.int8
    ).view(torch.uint8)
    kv_scales = (
        torch.rand((pages, BS), device="cuda", dtype=torch.float32) * 0.005 + 0.001
    ).contiguous()
    bt = torch.arange(pages, device="cuda", dtype=torch.int32).unsqueeze(0)
    cq = torch.tensor([0, Q], device="cuda", dtype=torch.int32)
    ck = torch.tensor([0, KV], device="cuda", dtype=torch.int32)
    valid_lens = torch.linspace(1024, KV, Q, device="cuda").to(torch.int32)
    valid_lens[-1] = KV - 17  # non-aligned tail
    logits_out = torch.full((Q, KV), float("-inf"), device="cuda", dtype=torch.bfloat16)
    dsv41_idx.dsa_indexer_mqa_logits_split(
        q_i8,
        cq,
        ck,
        kv_vals,
        kv_scales,
        bt,
        w_f32,
        max_q_len=Q,
        max_kv_len=KV,
        valid_lens=valid_lens,
        logits=logits_out,
    )
    keys_f = kv_vals.view(KV, D).view(torch.int8).float()
    scales_f = kv_scales.view(KV)
    for r in (0, 17, 255, Q - 1):
        end = int(valid_lens[r].item())
        exp = ((q_i8[r].float() @ keys_f[:end].T).relu() * w_f32[r, :, None]).sum(
            0
        ) * scales_f[:end]
        torch.testing.assert_close(
            logits_out[r, :end].float(), exp, rtol=0.008, atol=0.0005
        )
        assert logits_out[r, end:].isneginf().all()


def test_perf_indexer_fast_prefill_chunks_exact_parity(monkeypatch):
    """Zero-sync single-H2D _build_prefill_chunks_fast must match build_one_prefill_chunk."""
    from vllm_iluvatar.models.deepseek_v41.perf.ivcore11.indexer import (
        IluDeepseekV41IndexerMetadataBuilder,
    )
    from vllm_iluvatar.v1.attention.backends.mla.ilu_indexer import (
        split_indexer_prefill_chunks,
    )

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cpu":
        # Reference build_one_prefill_chunk/kv_spans_from_batches calls
        # pin_memory() unconditionally; stub it on CPU-only runs (matching
        # test_ilu_indexer_storage_mapping.py) while keeping real CUDA pinning
        # on GPU.
        monkeypatch.setattr(torch.Tensor, "pin_memory", lambda self: self)
    for compress_ratio in (1, 2):
        builder = object.__new__(IluDeepseekV41IndexerMetadataBuilder)
        builder.device = device
        builder.compress_ratio = compress_ratio
        builder.dcp_world_size = 1
        builder.dcp_rank = 0
        builder.cp_kv_cache_interleave_size = 1
        builder.max_prefill_buffer_size = 262144
        builder._prefill_ring_size = 2
        builder._prefill_ring_idx = 0
        builder._prefill_pin_ring = None
        builder._empty_i32 = torch.empty(0, dtype=torch.int32, device=device)

        # Case 1 (slot 0, pre-growth): single long request split into M-subchunks
        # Case 2 (slot 1, pre-growth): multi-request ragged batch (wraps idx -> 0)
        # Case 3 (slot 0 wraparound + growth): >16384 ints forces slot-0 resize to 32768
        # Case 4 (slot 1 wraparound, pre-growth cap): ragged batch on unresized slot 1
        # Case 5 (slot 0 post-growth reuse): smaller batch reuses resized slot 0
        cases = (
            ([4096], [200000], 1, (16384, 16384)),
            ([512, 1024, 256, 768], [32768, 65536, 4096, 131072], 0, (16384, 16384)),
            ([4096, 4096], [16384, 16384], 1, (32768, 16384)),
            ([256, 512], [8192, 16384], 0, (32768, 16384)),
            ([1024], [32768], 1, (32768, 16384)),
        )
        for q_lens, seq_lens, exp_next_idx, exp_caps in cases:
            qsl_cpu = torch.tensor(
                [0] + list(torch.tensor(q_lens).cumsum(0).tolist()), dtype=torch.int32
            )
            sl_cpu = torch.tensor(seq_lens, dtype=torch.int32)
            comp_sl = sl_cpu // compress_ratio if compress_ratio > 1 else sl_cpu
            bt = torch.arange(
                len(seq_lens) * 16, dtype=torch.int32, device=device
            ).view(len(seq_lens), 16)
            specs = split_indexer_prefill_chunks(
                comp_sl,
                torch.tensor(q_lens, dtype=torch.int32),
                builder.max_prefill_buffer_size,
                192 * 1024 * 1024,
                request_offset=0,
                logits_elem_bytes=2,
            )
            ref = [
                builder.build_one_prefill_chunk(
                    rs, qs, qsl_cpu, sl_cpu, bt, skip_kv_gather=qs.start > 0
                )
                for rs, qs in specs
            ]
            fast = builder._build_prefill_chunks_fast(specs, qsl_cpu, sl_cpu, bt)
            assert builder._prefill_ring_idx == exp_next_idx
            assert builder._prefill_pin_ring is not None
            for slot_i, exp_cap in enumerate(exp_caps):
                pin_cpu, _, gpu_buf, _ = builder._prefill_pin_ring[slot_i]
                assert pin_cpu.numel() == exp_cap
                assert gpu_buf.numel() == exp_cap
            assert len(fast) == len(ref)
            for f, r in zip(fast, ref):
                assert torch.equal(f.cu_seqlen_ks, r.cu_seqlen_ks)
                assert torch.equal(f.cu_seqlen_ke, r.cu_seqlen_ke)
                assert torch.equal(f.valid_lens, r.valid_lens)
                assert torch.equal(f.cu_seq_lens, r.cu_seq_lens)
                assert torch.equal(f.cu_seqlens_q, r.cu_seqlens_q)
                assert torch.equal(f.block_table, r.block_table)
                assert int(f.total_seq_lens) == int(r.total_seq_lens)
                assert f.token_start == r.token_start and f.token_end == r.token_end
                assert f.num_reqs == r.num_reqs
                assert f.max_context_len == r.max_context_len
                assert f.max_q_len == r.max_q_len
                assert f.skip_kv_gather == r.skip_kv_gather
                assert f.context_lower_bound == r.context_lower_bound
                assert f.cu_seqlens_q_cpu == r.cu_seqlens_q_cpu
                assert f.seq_lens_comp_cpu == r.seq_lens_comp_cpu


def _import_indexer_501_module(monkeypatch, module_name: str):
    import importlib
    import sys
    import types

    full_name = f"vllm_iluvatar.models.deepseek_v41.perf.ivcore11.{module_name}"
    common_name = "vllm_iluvatar.models.deepseek_v41.perf.ivcore11.indexer_501_common"
    if full_name in sys.modules and common_name in sys.modules:
        return sys.modules[full_name], sys.modules[common_name]
    try:
        import dsv41_kernels.ivcore11.sparse_indexer  # noqa: F401
    except ImportError:
        if "dsv41_kernels.ivcore11.sparse_indexer" not in sys.modules:
            pkg = types.ModuleType("dsv41_kernels")
            ivcore = types.ModuleType("dsv41_kernels.ivcore11")
            sparse_mod = types.ModuleType("dsv41_kernels.ivcore11.sparse_indexer")
            sparse_mod.DECODE_HYBRID_CROSSOVER = 16384
            sparse_mod.EAGER_PREFILL_DENSE_CROSSOVER = 32768
            ivcore.sparse_indexer = sparse_mod
            pkg.ivcore11 = ivcore
            monkeypatch.setitem(sys.modules, "dsv41_kernels", pkg)
            monkeypatch.setitem(sys.modules, "dsv41_kernels.ivcore11", ivcore)
            monkeypatch.setitem(
                sys.modules, "dsv41_kernels.ivcore11.sparse_indexer", sparse_mod
            )
    mod = importlib.import_module(full_name)
    common_mod = importlib.import_module(common_name)
    return mod, common_mod


def test_resolve_prefill_max_logits_bytes_caps_ivcore11_defaults(monkeypatch):
    from vllm.v1.attention.backend import CommonAttentionMetadata

    from vllm_iluvatar.models.deepseek_v41.perf.ivcore11 import indexer
    from vllm_iluvatar.v1.attention.backends.mla.ilu_indexer import (
        split_indexer_prefill_chunks,
    )

    producer_cfg = SimpleNamespace(
        kv_transfer_config=SimpleNamespace(kv_role="kv_producer")
    )
    consumer_cfg = SimpleNamespace(
        kv_transfer_config=SimpleNamespace(kv_role="kv_consumer")
    )
    bare_cfg = SimpleNamespace()

    monkeypatch.delenv("VLLM_SPARSE_INDEXER_MAX_LOGITS_MB", raising=False)
    monkeypatch.setitem(vars(indexer.envs), "VLLM_SPARSE_INDEXER_MAX_LOGITS_MB", 512)

    prod_budget = indexer._resolve_prefill_max_logits_bytes(producer_cfg)
    cons_budget = indexer._resolve_prefill_max_logits_bytes(consumer_cfg)
    bare_budget = indexer._resolve_prefill_max_logits_bytes(bare_cfg)
    assert prod_budget == 32 * 1024 * 1024
    assert cons_budget == 64 * 1024 * 1024
    assert bare_budget == 64 * 1024 * 1024

    # 98,304-token warmup compressed by ratio 2 -> 49,152 KV States; with BF16
    # logits (2 B/elem), each sub-chunk must stay <= 32 MiB instead of 192 MiB.
    specs = split_indexer_prefill_chunks(
        torch.tensor([49152], dtype=torch.int32),
        torch.tensor([2048], dtype=torch.int32),
        262144,
        prod_budget,
        logits_elem_bytes=2,
        logits_width_align=32,
    )
    assert len(specs) >= 6
    for _, qs in specs:
        assert (qs.stop - qs.start) * 49152 * 2 <= prod_budget

    # kv_consumer default 64 MiB splits KV=524288, Q=128 BF16 SWA replay into
    # two 64-row chunks (each 64 MiB).
    cons_specs = split_indexer_prefill_chunks(
        torch.tensor([524288], dtype=torch.int32),
        torch.tensor([128], dtype=torch.int32),
        524288,
        cons_budget,
        logits_elem_bytes=2,
        logits_width_align=32,
    )
    assert len(cons_specs) == 2
    for _, qs in cons_specs:
        assert (qs.stop - qs.start) == 64
        assert (qs.stop - qs.start) * 524288 * 2 <= cons_budget

    # Explicit env override (including explicit 512) and non-default monkeypatch
    # must be honored verbatim.
    monkeypatch.setenv("VLLM_SPARSE_INDEXER_MAX_LOGITS_MB", "512")
    monkeypatch.setitem(vars(indexer.envs), "VLLM_SPARSE_INDEXER_MAX_LOGITS_MB", 512)
    assert indexer._resolve_prefill_max_logits_bytes(producer_cfg) == 512 * 1024 * 1024

    monkeypatch.setenv("VLLM_SPARSE_INDEXER_MAX_LOGITS_MB", "128")
    monkeypatch.setitem(vars(indexer.envs), "VLLM_SPARSE_INDEXER_MAX_LOGITS_MB", 128)
    assert indexer._resolve_prefill_max_logits_bytes(producer_cfg) == 128 * 1024 * 1024

    monkeypatch.delenv("VLLM_SPARSE_INDEXER_MAX_LOGITS_MB", raising=False)
    monkeypatch.setitem(vars(indexer.envs), "VLLM_SPARSE_INDEXER_MAX_LOGITS_MB", 64)
    assert indexer._resolve_prefill_max_logits_bytes(producer_cfg) == 64 * 1024 * 1024

    # End-to-end builder.build() check on CPU.
    def _stub_slots(
        num_tokens,
        slot_mapping,
        query_start_loc,
        seq_lens,
        block_table,
        block_size,
        compress_ratio,
        out=None,
    ):
        assert out is not None
        out[:num_tokens].fill_(-1)
        return out[:num_tokens]

    monkeypatch.setattr(indexer, "get_compressed_slot_mapping", _stub_slots)
    builder = object.__new__(indexer.IluDeepseekV41IndexerMetadataBuilder)
    builder.device = torch.device("cpu")
    builder.vllm_config = producer_cfg
    builder.compress_ratio = 2
    builder.kernel_block_size = None
    builder.kv_cache_spec = SimpleNamespace(
        num_states=64, block_size=128, storage_block_size=128
    )
    builder.compressed_slot_mapping_buffer = torch.empty(2048, dtype=torch.int64)
    builder.reorder_batch_threshold = 1
    builder.use_flattening = False
    builder.pcp_world_size = 1
    builder.dcp_world_size = 1
    builder.dcp_rank = 0
    builder.cp_kv_cache_interleave_size = 1
    builder.max_prefill_buffer_size = 262144
    builder._fuse_decode_metadata = False
    builder._prefill_ring_size = 2
    builder._prefill_ring_idx = 0
    builder._prefill_pin_ring = None
    builder._empty_i32 = torch.empty(0, dtype=torch.int32)
    builder.req_id_per_token_buffer = torch.empty(2048, dtype=torch.int32)

    qsl = torch.tensor([0, 2048], dtype=torch.int32)
    seq_lens = torch.tensor([98304], dtype=torch.int32)
    common = CommonAttentionMetadata(
        query_start_loc=qsl,
        query_start_loc_cpu=qsl,
        seq_lens=seq_lens,
        seq_lens_cpu_upper_bound=seq_lens,
        num_reqs=1,
        num_actual_tokens=2048,
        max_query_len=2048,
        max_seq_len=98304,
        block_table_tensor=torch.arange(16, dtype=torch.int32).view(1, 16),
        slot_mapping=torch.zeros(2048, dtype=torch.int64),
    )
    common._token_to_req_indices_cache = torch.zeros(2048, dtype=torch.int32)

    monkeypatch.delenv("VLLM_SPARSE_INDEXER_MAX_LOGITS_MB", raising=False)
    monkeypatch.setitem(vars(indexer.envs), "VLLM_SPARSE_INDEXER_MAX_LOGITS_MB", 512)
    md_default = builder.build(0, common)
    assert md_default.prefill is not None
    assert len(md_default.prefill.chunks) >= 6
    for ch in md_default.prefill.chunks:
        assert (ch.token_end - ch.token_start) * ch.max_kv_len * 2 <= 32 * 1024 * 1024

    monkeypatch.setenv("VLLM_SPARSE_INDEXER_MAX_LOGITS_MB", "512")
    monkeypatch.setitem(vars(indexer.envs), "VLLM_SPARSE_INDEXER_MAX_LOGITS_MB", 512)
    md_explicit = builder.build(0, common)
    assert md_explicit.prefill is not None
    assert len(md_explicit.prefill.chunks) == 1

    # Unaligned compressed KV=8193, Q=2048 under default 32 MiB producer cap:
    # both dsv41_kernels and ixformer pad BF16 logits stride to 32 cols (8224).
    monkeypatch.delenv("VLLM_SPARSE_INDEXER_MAX_LOGITS_MB", raising=False)
    monkeypatch.setitem(vars(indexer.envs), "VLLM_SPARSE_INDEXER_MAX_LOGITS_MB", 512)
    for ratio in (2, 1):
        builder.compress_ratio = ratio
        seq_len_unaligned = torch.tensor([8193 * ratio], dtype=torch.int32)
        common_unaligned = CommonAttentionMetadata(
            query_start_loc=qsl,
            query_start_loc_cpu=qsl,
            seq_lens=seq_len_unaligned,
            seq_lens_cpu_upper_bound=seq_len_unaligned,
            num_reqs=1,
            num_actual_tokens=2048,
            max_query_len=2048,
            max_seq_len=8193 * ratio,
            block_table_tensor=torch.arange(16, dtype=torch.int32).view(1, 16),
            slot_mapping=torch.zeros(2048, dtype=torch.int64),
        )
        common_unaligned._token_to_req_indices_cache = torch.zeros(
            2048, dtype=torch.int32
        )
        md_unaligned = builder.build(0, common_unaligned)
        assert md_unaligned.prefill is not None
        assert [
            ch.token_end - ch.token_start for ch in md_unaligned.prefill.chunks
        ] == [
            2040,
            8,
        ]
        for ch in md_unaligned.prefill.chunks:
            assert ch.max_kv_len == 8193
            stride = ((ch.max_kv_len + 31) // 32) * 32
            assert stride == 8224
            assert (ch.token_end - ch.token_start) * stride * 2 <= 32 * 1024 * 1024


@pytest.mark.parametrize(
    "role,mode",
    [
        ("prefill", "plain"),
        ("prefill", "writer"),
        ("prefill", "plain_then_stock"),
        ("decode", "plain"),
        ("decode", "writer"),
        ("decode", "replay_then_decode"),
    ],
)
def test_prefill_indexer_501_releases_logits_between_chunks(monkeypatch, role, mode):
    import weakref

    from vllm.forward_context import override_forward_context

    from vllm_iluvatar.v1.attention.backends.mla.ilu_indexer import (
        IluDeepseekV32IndexerMetadata,
        IluDeepseekV32IndexerPrefillChunkMetadata,
        IluDeepseekV32IndexerPrefillMetadata,
    )

    mod_name = "prefill_indexer_501" if role == "prefill" else "decode_indexer_501"
    mod, common_mod = _import_indexer_501_module(monkeypatch, mod_name)
    monkeypatch.setattr(mod, "_can_use_501_split_int8", lambda *a, **kw: True)
    monkeypatch.delenv("VLLM_ILU_DSV41_PREFILL_ATTEST_DIR", raising=False)

    refs: list[weakref.ReferenceType[torch.Tensor]] = []
    live_before_alloc: list[int] = []
    live_before_stock: list[int] = []
    call_counter = {"n": 0}

    def _fake_split(
        q_chunk,
        cu_q,
        cu_kv,
        kv_cache,
        kv_scales,
        block_table,
        w_chunk,
        *,
        max_q_len,
        max_kv_len,
        max_context_len,
        valid_lens,
        logits=None,
        bounded,
    ):
        assert bounded is True
        assert logits is None
        live_before_alloc.append(sum(1 for r in refs if r() is not None))
        call_counter["n"] += 1
        marker = float(call_counter["n"])
        t = torch.full((q_chunk.shape[0], 16), marker, dtype=torch.bfloat16)
        refs.append(weakref.ref(t))
        return t

    def _fake_topk(logits, ks, ke, topk, out):
        out.fill_(int(logits[0, 0].item()))

    def _fake_select(logits, row_ke, out, scratch=None):
        out.fill_(int(logits[0, 0].item()) * 10)

    def _fake_stock(**kwargs):
        live_before_stock.append(sum(1 for r in refs if r() is not None))
        kwargs["out_chunk"].fill_(99)

    fake_idx = SimpleNamespace(
        dsa_indexer_mqa_logits_split=_fake_split,
        dsa_update_topk_indices=_fake_topk,
    )
    monkeypatch.setattr(common_mod, "dsv41_idx", fake_idx)
    monkeypatch.setattr(common_mod, "_select_candidate_blocks_501", _fake_select)
    monkeypatch.setattr(mod, "dsv41_idx", fake_idx)
    if role == "prefill":
        monkeypatch.setattr(mod, "_run_stock_chunk", _fake_stock)
        entry_fn = mod.ilu_dsv41_prefill_indexer_501
    else:
        monkeypatch.setattr(mod, "_get_device_scratch", lambda *a, **kw: {})
        monkeypatch.setattr(mod, "_select_candidate_blocks_501", _fake_select)
        entry_fn = mod.ilu_dsv41_decode_indexer_501

    def _make_chunk(token_start: int, rows: int, kv_len: int):
        return IluDeepseekV32IndexerPrefillChunkMetadata(
            cu_seqlens_q=torch.tensor([0, rows], dtype=torch.int32),
            cu_seq_lens=torch.tensor([0, kv_len], dtype=torch.int32),
            cu_seqlen_ks=torch.zeros(rows, dtype=torch.int32),
            cu_seqlen_ke=torch.full((rows,), kv_len, dtype=torch.int32),
            valid_lens=torch.full((rows,), kv_len, dtype=torch.int32),
            token_to_seq=torch.zeros(rows, dtype=torch.int32),
            total_seq_lens=kv_len,
            num_reqs=1,
            max_q_len=rows,
            max_kv_len=kv_len,
            max_context_len=kv_len,
            block_table=torch.zeros((1, 1), dtype=torch.int32),
            token_start=token_start,
            token_end=token_start + rows,
        )

    decode_md = None
    num_decodes = 0
    num_decode_tokens = 0
    if mode == "plain_then_stock":
        chunks = [_make_chunk(0, 1024, 65536), _make_chunk(1024, 256, 4096)]
        max_kv_len = 65536
        c0_end = 1024
    elif mode == "replay_then_decode":
        num_decodes = 1
        num_decode_tokens = 2
        chunks = [_make_chunk(2, 64, 524288)]
        max_kv_len = 524288
        c0_end = 66
        decode_md = SimpleNamespace(
            cu_seqlens_q=torch.tensor([0, 2], dtype=torch.int32),
            cu_seqlens_kv=torch.tensor([0, 524288], dtype=torch.int32),
            cu_seqlen_ks=torch.zeros(2, dtype=torch.int32),
            cu_seqlen_ke=torch.full((2,), 524288, dtype=torch.int32),
            valid_lens=torch.full((2,), 524288, dtype=torch.int32),
            block_table=torch.zeros((1, 1), dtype=torch.int32),
            max_q_len=2,
            max_kv_len=524288,
            max_context_len=524288,
        )
    elif role == "decode":
        chunks = [_make_chunk(0, 64, 524288), _make_chunk(64, 64, 524288)]
        max_kv_len = 524288
        c0_end = 64
    else:
        chunks = [_make_chunk(0, 1024, 65536), _make_chunk(1024, 1024, 65536)]
        max_kv_len = 65536
        c0_end = 1024

    total_rows = chunks[-1].token_end
    md = IluDeepseekV32IndexerMetadata(
        seq_lens=torch.tensor([max_kv_len], dtype=torch.int32),
        num_reqs=1 + num_decodes,
        max_query_len=max(c.max_q_len for c in chunks),
        max_seq_len=max_kv_len,
        num_actual_tokens=total_rows,
        num_decode_tokens=num_decode_tokens,
        num_decodes=num_decodes,
        num_prefills=1,
        num_prefill_tokens=total_rows - num_decode_tokens,
        slot_mapping=torch.full((total_rows,), -1, dtype=torch.int64),
        prefill=IluDeepseekV32IndexerPrefillMetadata(chunks=chunks),
        decode=decode_md,
    )
    prefix = "model.layers.2.attn.indexer.k_cache"
    kv_scales = torch.ones((1, 64), dtype=torch.float32)
    ctx = SimpleNamespace(
        attn_metadata={prefix: md},
        no_compile_layers={
            prefix: SimpleNamespace(split_indexer=True, kv_cache_scales=kv_scales)
        },
    )
    q = torch.zeros((total_rows, 32, 128), dtype=torch.int8)
    kv_cache = torch.zeros((1, 64, 128), dtype=torch.uint8)
    w = torch.ones((total_rows, 32), dtype=torch.float32)
    hidden = torch.zeros((total_rows, 16), dtype=torch.bfloat16)
    out = torch.full((total_rows, 512), -1, dtype=torch.int32)
    cand = (
        torch.full((total_rows, 2048), -1, dtype=torch.int32)
        if mode == "writer"
        else None
    )

    with override_forward_context(ctx):
        entry_fn(
            hidden,
            prefix,
            kv_cache,
            q,
            None,
            w,
            512,
            128,
            max_kv_len,
            max_kv_len,
            out,
            skip_k_cache_insert=True,
            candidate_blocks=cand,
            candidate_block_size=8 if mode == "writer" else 0,
            candidate_write=mode == "writer",
        )

    assert all(r() is None for r in refs)
    if mode == "plain_then_stock":
        assert live_before_alloc == [0]
        assert live_before_stock == [0]
        assert (out[:c0_end] == 1).all()
        assert (out[c0_end:] == 99).all()
    elif mode == "replay_then_decode":
        assert live_before_alloc == [0, 0]
        assert (out[2:c0_end] == 1).all()
        assert (out[:2] == 2).all()
    elif mode == "writer":
        assert live_before_alloc == [0, 0]
        assert (out[:c0_end] == 1).all()
        assert (out[c0_end:] == 2).all()
        assert cand is not None
        assert (cand[:c0_end] == 10).all()
        assert (cand[c0_end:] == 20).all()
    else:
        assert live_before_alloc == [0, 0]
        assert (out[:c0_end] == 1).all()
        assert (out[c0_end:] == 2).all()


@pytest.mark.skipif(
    not _has_dsv41_indexer(), reason="Requires BI-V150S CUDA + dsv41_ops + ixformer"
)
@pytest.mark.parametrize("role", ["prefill", "decode"])
@torch.inference_mode()
def test_prefill_indexer_501_multi_chunk_peak_memory_and_topk(monkeypatch, role):
    from vllm.forward_context import override_forward_context

    from vllm_iluvatar.model_executor.layers.sparse_attn_indexer import (
        ilu_sparse_attn_indexer,
    )
    from vllm_iluvatar.v1.attention.backends.mla.ilu_indexer import (
        IluDeepseekV32IndexerMetadata,
        IluDeepseekV32IndexerPrefillChunkMetadata,
        IluDeepseekV32IndexerPrefillMetadata,
    )

    if role == "prefill":
        from vllm_iluvatar.models.deepseek_v41.perf.ivcore11.prefill_indexer_501 import (
            ilu_dsv41_prefill_indexer_501 as entry_fn,
        )
    else:
        from vllm_iluvatar.models.deepseek_v41.perf.ivcore11 import decode_indexer_501

        entry_fn = decode_indexer_501.ilu_dsv41_decode_indexer_501

    monkeypatch.delenv("VLLM_ILU_DSV41_PREFILL_ATTEST_DIR", raising=False)
    monkeypatch.setenv("VLLM_ILU_V41_INDEXER_KV_DTYPE", "int8")

    KV, Q_TOTAL, CHUNK_Q, H, D, TOPK, BS = 65536, 2048, 1024, 32, 128, 512, 64
    CHUNK_LOGITS_BYTES = CHUNK_Q * KV * 2  # 128 MiB BF16 per chunk
    pages = KV // BS
    torch.manual_seed(20261222)

    kv_vals = torch.randint(
        -30, 31, (pages, BS, D), device="cuda", dtype=torch.int8
    ).view(torch.uint8)
    kv_scales = (
        torch.rand((pages, BS), device="cuda", dtype=torch.float32) * 0.005 + 0.001
    ).contiguous()
    bt = torch.arange(pages, device="cuda", dtype=torch.int32).unsqueeze(0)
    q_i8 = torch.randint(-40, 41, (Q_TOTAL, H, D), device="cuda", dtype=torch.int8)
    w_f32 = (
        torch.rand((Q_TOTAL, H), device="cuda", dtype=torch.float32) * 0.02
    ).contiguous()
    hidden = torch.zeros((Q_TOTAL, 16), device="cuda", dtype=torch.bfloat16)
    prefix = "model.layers.2.attn.indexer.k_cache"
    cache_layer = SimpleNamespace(split_indexer=True, kv_cache_scales=kv_scales)

    if role == "decode":
        # Pre-warm device scratch outside peak delta measurement.
        decode_indexer_501._get_device_scratch(q_i8.device)

    def _chunk(t0: int, rows: int):
        ke = torch.arange(
            KV - Q_TOTAL + t0 + 1,
            KV - Q_TOTAL + t0 + rows + 1,
            device="cuda",
            dtype=torch.int32,
        )
        return IluDeepseekV32IndexerPrefillChunkMetadata(
            cu_seqlens_q=torch.tensor([0, rows], device="cuda", dtype=torch.int32),
            cu_seq_lens=torch.tensor([0, KV], device="cuda", dtype=torch.int32),
            cu_seqlen_ks=torch.zeros((rows,), device="cuda", dtype=torch.int32),
            cu_seqlen_ke=ke,
            valid_lens=ke.clone(),
            token_to_seq=torch.zeros((rows,), device="cuda", dtype=torch.int32),
            total_seq_lens=KV,
            num_reqs=1,
            max_q_len=rows,
            max_kv_len=KV,
            max_context_len=KV,
            block_table=bt,
            token_start=t0,
            token_end=t0 + rows,
        )

    def _ctx(chunks, total_rows: int):
        md = IluDeepseekV32IndexerMetadata(
            seq_lens=torch.tensor([KV], device="cuda", dtype=torch.int32),
            num_reqs=1,
            max_query_len=max(c.max_q_len for c in chunks),
            max_seq_len=KV,
            num_actual_tokens=total_rows,
            num_decode_tokens=0,
            num_decodes=0,
            num_prefills=1,
            num_prefill_tokens=total_rows,
            slot_mapping=torch.full(
                (total_rows,), -1, device="cuda", dtype=torch.int64
            ),
            prefill=IluDeepseekV32IndexerPrefillMetadata(chunks=chunks),
            decode=None,
        )
        return SimpleNamespace(
            attn_metadata={prefix: md},
            no_compile_layers={prefix: cache_layer},
        )

    c0 = _chunk(0, CHUNK_Q)
    c1 = _chunk(CHUNK_Q, CHUNK_Q)
    c1_alone = _chunk(0, CHUNK_Q)
    c1_alone.cu_seqlen_ke = c1.cu_seqlen_ke
    c1_alone.valid_lens = c1.valid_lens

    from dsv41_kernels.ivcore11 import sparse_indexer as dsv41_idx

    for is_writer in (False, True):
        out_two = torch.full((Q_TOTAL, TOPK), -99, device="cuda", dtype=torch.int32)
        out_c0 = torch.full((CHUNK_Q, TOPK), -99, device="cuda", dtype=torch.int32)
        out_c1 = torch.full((CHUNK_Q, TOPK), -99, device="cuda", dtype=torch.int32)
        cand_two = (
            torch.full((Q_TOTAL, 2048), -1, device="cuda", dtype=torch.int32)
            if is_writer
            else None
        )
        cand_c0 = (
            torch.full((CHUNK_Q, 2048), -1, device="cuda", dtype=torch.int32)
            if is_writer
            else None
        )
        cand_c1 = (
            torch.full((CHUNK_Q, 2048), -1, device="cuda", dtype=torch.int32)
            if is_writer
            else None
        )
        cand_bs = 8 if is_writer else 0

        # Measure single 128 MiB chunk peak delta
        torch.cuda.synchronize()
        torch.cuda.empty_cache()
        base_1 = torch.cuda.memory_allocated()
        torch.cuda.reset_peak_memory_stats()
        with override_forward_context(_ctx([c0], CHUNK_Q)):
            entry_fn(
                hidden[:CHUNK_Q],
                prefix,
                kv_vals,
                q_i8[:CHUNK_Q],
                None,
                w_f32[:CHUNK_Q],
                TOPK,
                D,
                KV,
                KV,
                out_c0,
                skip_k_cache_insert=True,
                candidate_blocks=cand_c0,
                candidate_block_size=cand_bs,
                candidate_write=is_writer,
            )
        torch.cuda.synchronize()
        peak_1 = torch.cuda.max_memory_allocated() - base_1

        with override_forward_context(_ctx([c1_alone], CHUNK_Q)):
            entry_fn(
                hidden[CHUNK_Q:],
                prefix,
                kv_vals,
                q_i8[CHUNK_Q:],
                None,
                w_f32[CHUNK_Q:],
                TOPK,
                D,
                KV,
                KV,
                out_c1,
                skip_k_cache_insert=True,
                candidate_blocks=cand_c1,
                candidate_block_size=cand_bs,
                candidate_write=is_writer,
            )

        # Measure two consecutive 128 MiB chunks peak delta
        torch.cuda.synchronize()
        torch.cuda.empty_cache()
        base_2 = torch.cuda.memory_allocated()
        torch.cuda.reset_peak_memory_stats()
        with override_forward_context(_ctx([c0, c1], Q_TOTAL)):
            entry_fn(
                hidden,
                prefix,
                kv_vals,
                q_i8,
                None,
                w_f32,
                TOPK,
                D,
                KV,
                KV,
                out_two,
                skip_k_cache_insert=True,
                candidate_blocks=cand_two,
                candidate_block_size=cand_bs,
                candidate_write=is_writer,
            )
        torch.cuda.synchronize()
        peak_2 = torch.cuda.max_memory_allocated() - base_2

        assert peak_1 >= CHUNK_LOGITS_BYTES, (role, is_writer, peak_1)
        assert peak_2 < peak_1 + 32 * 1024 * 1024, (role, is_writer, peak_1, peak_2)
        assert peak_2 < 2 * CHUNK_LOGITS_BYTES, (role, is_writer, peak_2)

        assert torch.equal(out_two[:CHUNK_Q], out_c0)
        assert torch.equal(out_two[CHUNK_Q:], out_c1)
        if is_writer:
            assert cand_two is not None and cand_c0 is not None and cand_c1 is not None
            assert torch.equal(cand_two[:CHUNK_Q], cand_c0)
            assert torch.equal(cand_two[CHUNK_Q:], cand_c1)

        # Verify valid unique indices and BF16 value multiset parity vs stock
        out_ref = torch.full((Q_TOTAL, TOPK), -99, device="cuda", dtype=torch.int32)
        cand_ref = (
            torch.full((Q_TOTAL, 2048), -1, device="cuda", dtype=torch.int32)
            if is_writer
            else None
        )
        with override_forward_context(_ctx([c0, c1], Q_TOTAL)):
            ilu_sparse_attn_indexer(
                hidden,
                prefix,
                kv_vals,
                q_i8,
                None,
                w_f32,
                TOPK,
                D,
                KV,
                KV,
                out_ref,
                skip_k_cache_insert=True,
                candidate_blocks=cand_ref,
                candidate_block_size=cand_bs,
                candidate_write=is_writer,
            )
        sample_rows = [0, 511, 1023, 1024, 1535, 2047]
        logits_s = torch.empty(
            (len(sample_rows), KV), device="cuda", dtype=torch.bfloat16
        )
        ke_all = torch.cat([c0.cu_seqlen_ke, c1.cu_seqlen_ke])
        idx_t = torch.tensor(sample_rows, device="cuda", dtype=torch.long)
        dsv41_idx.dsa_indexer_mqa_logits_split(
            q_i8[idx_t].contiguous(),
            torch.tensor([0, len(sample_rows)], device="cuda", dtype=torch.int32),
            torch.tensor([0, KV], device="cuda", dtype=torch.int32),
            kv_vals,
            kv_scales,
            bt,
            w_f32[idx_t].contiguous(),
            max_q_len=len(sample_rows),
            max_kv_len=KV,
            valid_lens=ke_all[idx_t].contiguous(),
            logits=logits_s,
        )
        for i, row in enumerate(sample_rows):
            ke_val = int(ke_all[row].item())
            got = out_two[row].long()
            assert (got >= 0).all() and (got < ke_val).all()
            assert got.unique().numel() == TOPK
            rv = logits_s[i, out_ref[row].long()].sort(descending=True).values
            cv = logits_s[i, got].sort(descending=True).values
            assert torch.equal(cv, rv), (is_writer, row)
