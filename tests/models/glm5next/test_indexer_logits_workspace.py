# SPDX-License-Identifier: Apache-2.0
"""Workspace reservation and reuse for GLM5Next kpool sparse indexer logits."""

from types import SimpleNamespace

import pytest
import torch
import vllm.envs as envs
from vllm.utils.math_utils import cdiv, round_up
from vllm.v1.worker import workspace as vllm_workspace

from vllm_iluvatar.models.glm5next import attention as glm5_attn
from vllm_iluvatar.models.glm5next import sparse_indexer as glm5_idx
from vllm_iluvatar.v1.attention.backends.mla import ilu_indexer


def _make_cfg(
    *,
    query_len: int,
    token_budget: int,
    max_num_seqs: int,
    max_model_len: int,
    block_size: int = 9728,
):
    return SimpleNamespace(
        scheduler_config=SimpleNamespace(
            max_num_batched_tokens=token_budget,
            max_num_seqs=max_num_seqs,
        ),
        uniform_decode_query_len=query_len,
        model_config=SimpleNamespace(
            max_model_len=max_model_len,
            hf_config=SimpleNamespace(architectures=["Glm5NextForCausalLM"]),
        ),
        compilation_config=SimpleNamespace(static_forward_context={}),
        cache_config=SimpleNamespace(block_size=block_size),
        quant_config=None,
    )


@pytest.mark.parametrize(
    "query_len,token_budget,max_num_seqs,max_model_len,logits_mb,index_dtype,elem_bytes",
    [
        (
            6,
            4096,
            1024,
            262144,
            512,
            "bf16",
            4,
        ),  # Prefill PP8 default: decode_rows=4096 -> 512 MiB
        (6, 2048, 192, 262144, 512, "bf16", 4),  # Decode DP8 default: prefill dominates
        (6, 4096, 256, 262144, 256, "bf16", 4),  # Reduced logits MB cap
        (6, 4096, 1024, 262144, 512, "int8", 2),  # INT8 uses 2-byte chunk budget
        (6, 4096, 256, 262144, 512, "fp8", 4),  # FP8 uses 4-byte chunk budget
        (
            6,
            2048,
            192,
            131073,
            1,
            "bf16",
            4,
        ),  # Non-aligned max_model_len exercises cdiv + 32-elem stride rounding
    ],
)
def test_glm5next_indexer_cache_reserves_shared_workspace(
    monkeypatch,
    query_len,
    token_budget,
    max_num_seqs,
    max_model_len,
    logits_mb,
    index_dtype,
    elem_bytes,
):
    index_kpool = 4
    cfg = _make_cfg(
        query_len=query_len,
        token_budget=token_budget,
        max_num_seqs=max_num_seqs,
        max_model_len=max_model_len,
    )
    monkeypatch.setattr(glm5_attn, "get_current_vllm_config_or_none", lambda: cfg)
    monkeypatch.setattr(
        "vllm.model_executor.models.deepseek_v2.get_current_vllm_config", lambda: cfg
    )
    monkeypatch.setattr(
        ilu_indexer, "indexer_kv_dtype_for_config", lambda _c: index_dtype
    )
    monkeypatch.setattr(envs, "VLLM_SPARSE_INDEXER_MAX_LOGITS_MB", logits_mb)

    calls = []

    def get_simultaneous(spec):
        calls.append(spec)
        return [torch.empty(spec[0], dtype=spec[1], device="meta")]

    monkeypatch.setattr(
        glm5_attn,
        "current_workspace_manager",
        lambda: SimpleNamespace(get_simultaneous=get_simultaneous),
    )

    scale_fmt = {"bf16": "None", "int8": "float32", "fp8": "ue8m0"}[index_dtype]
    cache = glm5_attn.IluGlm5NextIndexerCache(
        head_dim=128,
        dtype=torch.bfloat16,
        prefix="layers.0.indexer.k_cache",
        cache_config=cfg.cache_config,
        index_kpool=index_kpool,
        scale_fmt=scale_fmt,
    )
    decode_rows = min(token_budget, max_num_seqs * query_len)
    aligned_pool_len = round_up(cdiv(max_model_len, index_kpool), 32)
    prefill_elements = min(
        logits_mb * 1024 * 1024 // elem_bytes + token_budget * 31,
        token_budget * aligned_pool_len,
    )
    expected = max(
        prefill_elements,
        decode_rows * aligned_pool_len,
        aligned_pool_len,
    )
    assert cache.logits_elements == expected
    assert len(calls) == 1
    assert calls[0] == ((expected,), torch.bfloat16)
    ws = cache.logits_workspace()
    assert ws is not None and ws.shape == (expected,) and ws.dtype == torch.bfloat16


@pytest.mark.parametrize("index_dtype", ["bf16", "fp8", "int8"])
def test_short_context_caps_workspace_to_reachable_shape(monkeypatch, index_dtype):
    """Short context must cap prefill scratch at tokens * aligned_pool_len."""
    # Mirrors GLM-5.3-Flash short-context serve (8192 ctx, 2048 tokens, 64 reqs, MTP=3).
    cfg = _make_cfg(
        query_len=4,
        token_budget=2048,
        max_num_seqs=64,
        max_model_len=8192,
    )
    monkeypatch.setattr(
        ilu_indexer, "indexer_kv_dtype_for_config", lambda _c: index_dtype
    )
    monkeypatch.setattr(envs, "VLLM_SPARSE_INDEXER_MAX_LOGITS_MB", 512)

    elems = ilu_indexer.indexer_logits_workspace_elements(cfg, compress_ratio=4)
    # 2048 tokens * 2048 pools = 4,194,304 BF16 elems (8 MiB), not 256/512 MiB.
    assert elems == 2048 * 2048


@pytest.mark.parametrize(
    "index_dtype,logits_mb,subchunk_q_align",
    [
        ("bf16", 1, 1),
        ("int8", 1, 256),
        ("fp8", 4, 1),
    ],
)
def test_prefill_chunker_always_fits_reserved_workspace(
    monkeypatch, index_dtype, logits_mb, subchunk_q_align
):
    """Real split_indexer_prefill_chunks output must fit indexer_logits_workspace_elements."""
    max_model_len = 131073
    index_kpool = 4
    token_budget = 2048
    cfg = _make_cfg(
        query_len=1,
        token_budget=token_budget,
        max_num_seqs=16,
        max_model_len=max_model_len,
    )
    monkeypatch.setattr(
        ilu_indexer, "indexer_kv_dtype_for_config", lambda _c: index_dtype
    )
    monkeypatch.setattr(envs, "VLLM_SPARSE_INDEXER_MAX_LOGITS_MB", logits_mb)

    capacity = ilu_indexer.indexer_logits_workspace_elements(
        cfg, compress_ratio=index_kpool
    )
    scratch = torch.empty(capacity, dtype=torch.bfloat16, device="meta")
    elem_bytes = ilu_indexer.prefill_logits_elem_bytes_for_dtype(index_dtype)

    # Mix short, unaligned, and full-context overflowing requests.
    seq_lens = torch.tensor(
        [37, 129, cdiv(max_model_len, index_kpool)], dtype=torch.int32
    )
    query_lens = torch.tensor([37, 129, 1024], dtype=torch.int32)
    chunk_specs = ilu_indexer.split_indexer_prefill_chunks(
        seq_lens,
        query_lens,
        max_model_len * 40,
        max_logits_bytes=logits_mb * 1024 * 1024,
        logits_elem_bytes=elem_bytes,
        subchunk_q_align=subchunk_q_align,
    )
    assert chunk_specs
    for req_slice, query_slice in chunk_specs:
        rows = query_slice.stop - query_slice.start
        cols = int(seq_lens[req_slice].max().item())
        view = glm5_idx._logits_view(scratch, rows, cols, torch.bfloat16)
        assert view is not None
        assert view.shape == (rows, cols)
        assert view.stride(0) == round_up(cols, 32)


@pytest.mark.parametrize(
    "scale_fmt,target_op,q_dtype",
    [
        ("None", "dsa_indexer_mqa_logits_with_kvcache", torch.bfloat16),
        ("None", "dsa_indexer_mqa_logits_with_kvcache", torch.float16),
        ("float32", "dsa_indexer_mqa_logits_with_kvcache", torch.int8),
        ("ue8m0", "dsa_indexer_mqa_logits_with_kvcache_fp8", torch.uint8),
    ],
)
def test_kpool_prefill_and_decode_reuse_aligned_logits_workspace(
    monkeypatch, scale_fmt, target_op, q_dtype
):
    scratch = torch.empty(16384, dtype=torch.bfloat16)
    seen_logits = []

    def fake_mqa(*args, **kwargs):
        logits = kwargs.get("logits")
        assert logits is not None
        seen_logits.append(logits)
        return logits

    monkeypatch.setattr(glm5_idx.ixfops, target_op, fake_mqa)
    monkeypatch.setattr(
        glm5_idx,
        "_select_pools_and_expand",
        lambda *args, **kwargs: None,
    )

    # Chunk 1: 4 tokens, unaligned width 37 -> stride must be 64 (128B aligned).
    # Chunk 2: 3 tokens, width 128 -> stride 128; reuses exact same base ptr.
    chunk1 = SimpleNamespace(
        token_start=2,
        token_end=6,
        max_context_len=37,
        max_q_len=4,
        max_kv_len=37,
        block_table=torch.zeros((1, 1), dtype=torch.int32),
        cu_seqlens_q=torch.tensor([0, 4], dtype=torch.int32),
        cu_seq_lens=torch.tensor([0, 37], dtype=torch.int32),
        cu_seqlen_ks=torch.zeros(4, dtype=torch.int32),
        cu_seqlen_ke=torch.full((4,), 37, dtype=torch.int32),
        valid_lens=torch.full((4,), 37, dtype=torch.int32),
    )
    chunk2 = SimpleNamespace(
        token_start=6,
        token_end=9,
        max_context_len=128,
        max_q_len=3,
        max_kv_len=128,
        block_table=torch.zeros((1, 2), dtype=torch.int32),
        cu_seqlens_q=torch.tensor([0, 3], dtype=torch.int32),
        cu_seq_lens=torch.tensor([0, 128], dtype=torch.int32),
        cu_seqlen_ks=torch.zeros(3, dtype=torch.int32),
        cu_seqlen_ke=torch.full((3,), 128, dtype=torch.int32),
        valid_lens=torch.full((3,), 128, dtype=torch.int32),
    )
    decode_md = SimpleNamespace(
        max_context_len=65,
        max_q_len=1,
        max_kv_len=65,
        block_table=torch.zeros((2, 2), dtype=torch.int32),
        cu_seqlens_q=torch.tensor([0, 1, 2], dtype=torch.int32),
        cu_seqlens_kv=torch.tensor([0, 65, 130], dtype=torch.int32),
        cu_seqlen_ks=torch.tensor([0, 65], dtype=torch.int32),
        cu_seqlen_ke=torch.tensor([65, 130], dtype=torch.int32),
        valid_lens=torch.tensor([65, 65], dtype=torch.int32),
        float_score_queries=lambda: (torch.tensor([0, 1, 2], dtype=torch.int32), False),
    )
    md = object.__new__(glm5_idx.IluDeepseekV32IndexerMetadata)
    md.slot_mapping = torch.arange(9, dtype=torch.int64)
    md.num_decodes = 2
    md.num_prefills = 2
    md.num_decode_tokens = 2
    md.max_seq_len = 5000
    md.prefill = SimpleNamespace(chunks=[chunk1, chunk2])
    md.decode = decode_md

    monkeypatch.setattr(
        glm5_idx,
        "get_forward_context",
        lambda: SimpleNamespace(attn_metadata={"k": md}),
    )

    hidden = torch.empty(9, 16, dtype=torch.bfloat16)
    kv_cache = torch.empty(2, 64, 128, dtype=torch.uint8)
    q_quant = torch.empty(9, 32, 128, dtype=q_dtype)
    weights = torch.empty(9, 32, dtype=torch.float32)
    positions = torch.full((9,), 4096, dtype=torch.int64)
    topk_buf = torch.empty(9, 512, dtype=torch.int32)

    glm5_idx.ilu_sparse_attn_indexer_kpool(
        hidden,
        "k",
        kv_cache,
        q_quant,
        None,
        None,
        weights,
        128,
        scale_fmt,
        2048,
        128,
        65536,
        65536,
        topk_buf,
        skip_k_cache_insert=True,
        index_kpool=4,
        positions=positions,
        compact_pool_indices=True,
        logits_workspace=scratch,
    )

    assert len(seen_logits) == 3
    expected_dtype = q_dtype if scale_fmt == "None" else torch.bfloat16
    assert seen_logits[0].shape == (4, 37)
    assert seen_logits[0].stride() == (64, 1)
    assert seen_logits[1].shape == (3, 128)
    assert seen_logits[1].stride() == (128, 1)
    assert seen_logits[2].shape == (2, 65)
    assert seen_logits[2].stride() == (96, 1)
    for tensor in seen_logits:
        assert tensor.dtype == expected_dtype
        assert tensor.data_ptr() == scratch.data_ptr()


def test_kpool_decode_zero_context_fills_minus_one_and_preserves_prefill(monkeypatch):
    """max_context_len == 0 skips decode logits, clears decode rows, keeps prefill."""
    scratch = torch.empty(4096, dtype=torch.bfloat16)
    called_widths = []

    def fake_mqa(*args, **kwargs):
        logits = kwargs["logits"]
        called_widths.append(logits.shape)
        return logits

    def fake_select(logits, ks, ke, pos, topk, kpool, out_rows, compact):
        out_rows.fill_(7)

    monkeypatch.setattr(
        glm5_idx.ixfops, "dsa_indexer_mqa_logits_with_kvcache", fake_mqa
    )
    monkeypatch.setattr(glm5_idx, "_select_pools_and_expand", fake_select)

    chunk = SimpleNamespace(
        token_start=2,
        token_end=5,
        max_context_len=33,
        max_q_len=3,
        max_kv_len=33,
        block_table=torch.zeros((1, 1), dtype=torch.int32),
        cu_seqlens_q=torch.tensor([0, 3], dtype=torch.int32),
        cu_seq_lens=torch.tensor([0, 33], dtype=torch.int32),
        cu_seqlen_ks=torch.zeros(3, dtype=torch.int32),
        cu_seqlen_ke=torch.full((3,), 33, dtype=torch.int32),
        valid_lens=torch.full((3,), 33, dtype=torch.int32),
    )
    md = object.__new__(glm5_idx.IluDeepseekV32IndexerMetadata)
    md.slot_mapping = torch.arange(5, dtype=torch.int64)
    md.num_decodes = 2
    md.num_prefills = 1
    md.num_decode_tokens = 2
    md.max_seq_len = 5000
    md.prefill = SimpleNamespace(chunks=[chunk])
    md.decode = SimpleNamespace(max_context_len=0)

    monkeypatch.setattr(
        glm5_idx,
        "get_forward_context",
        lambda: SimpleNamespace(attn_metadata={"k": md}),
    )

    topk_buf = torch.full((5, 8), 99, dtype=torch.int32)
    glm5_idx.ilu_sparse_attn_indexer_kpool(
        torch.empty(5, 16, dtype=torch.bfloat16),
        "k",
        torch.empty(1, 64, 128, dtype=torch.bfloat16),
        torch.empty(5, 32, 128, dtype=torch.bfloat16),
        None,
        None,
        torch.empty(5, 32, dtype=torch.float32),
        128,
        "None",
        2048,
        128,
        65536,
        65536,
        topk_buf,
        skip_k_cache_insert=True,
        index_kpool=4,
        positions=torch.full((5,), 4096, dtype=torch.int64),
        compact_pool_indices=True,
        logits_workspace=lambda: scratch,
    )

    assert called_widths == [(3, 33)]
    assert torch.all(topk_buf[:2] == -1)
    assert torch.all(topk_buf[2:5] == 7)


def test_forward_cuda_passes_lazy_workspace_resolver(monkeypatch):
    """forward_cuda passes a callable so eager replays see resized workspaces."""
    ws_first = torch.empty(4096, dtype=torch.bfloat16)
    ws_resized = torch.empty(8192, dtype=torch.bfloat16)
    active = [ws_first]
    captured = {}

    def fake_kpool(*args):
        captured["resolver"] = args[-1]
        return args[13]

    monkeypatch.setattr(glm5_idx, "ilu_sparse_attn_indexer_kpool", fake_kpool)

    op = object.__new__(glm5_idx.IluSparseAttnIndexerKpool)
    op.k_cache = SimpleNamespace(
        prefix="k",
        kv_cache=torch.empty(1),
        logits_workspace=lambda: active[0],
    )
    op.tail_cache = SimpleNamespace(prefix="t", kv_cache=torch.empty(1))
    op.quant_block_size = 128
    op.scale_fmt = "None"
    op.topk_tokens = 2048
    op.head_dim = 128
    op.max_pool_len = 65536
    op.max_total_seq_len = 65536
    op.topk_indices_buffer = torch.empty(1, 512, dtype=torch.int32)
    op.skip_k_cache_insert = True
    op.use_fp4_cache = False
    op.compact_pool_indices = True

    op.forward_cuda(
        torch.empty(1, 16, dtype=torch.bfloat16),
        torch.empty(1, 32, 128, dtype=torch.bfloat16),
        torch.empty(1, 128, dtype=torch.bfloat16),
        torch.empty(1, 32, dtype=torch.float32),
        index_kpool=4,
    )
    resolver = captured["resolver"]
    assert callable(resolver)
    assert resolver().data_ptr() == ws_first.data_ptr()

    # Simulate WorkspaceManager growth between capture and eager replay.
    active[0] = ws_resized
    assert resolver().data_ptr() == ws_resized.data_ptr()

    # Fallback when k_cache does not expose logits_workspace.
    op.k_cache = SimpleNamespace(prefix="k", kv_cache=torch.empty(1))
    op.forward_cuda(
        torch.empty(1, 16, dtype=torch.bfloat16),
        torch.empty(1, 32, 128, dtype=torch.bfloat16),
        torch.empty(1, 128, dtype=torch.bfloat16),
        torch.empty(1, 32, dtype=torch.float32),
        index_kpool=4,
    )
    assert captured["resolver"] is None


def test_real_workspace_manager_shares_buffer_and_survives_lock(monkeypatch):
    """Reservation before MLA q_concat shares one backing buffer under lock()."""
    cfg = _make_cfg(
        query_len=2,
        token_budget=64,
        max_num_seqs=16,
        max_model_len=1024,
        block_size=256,
    )
    monkeypatch.setattr(glm5_attn, "get_current_vllm_config_or_none", lambda: cfg)
    monkeypatch.setattr(
        "vllm.model_executor.models.deepseek_v2.get_current_vllm_config", lambda: cfg
    )
    monkeypatch.setattr(ilu_indexer, "indexer_kv_dtype_for_config", lambda _c: "bf16")
    monkeypatch.setattr(envs, "VLLM_SPARSE_INDEXER_MAX_LOGITS_MB", 1)

    mgr = vllm_workspace.WorkspaceManager(torch.device("cpu"))
    monkeypatch.setattr(glm5_attn, "current_workspace_manager", lambda: mgr)

    cache = glm5_attn.IluGlm5NextIndexerCache(
        head_dim=128,
        dtype=torch.bfloat16,
        prefix="layers.0.indexer.k_cache",
        cache_config=cfg.cache_config,
        index_kpool=4,
        scale_fmt="None",
    )
    (q_concat_buf,) = mgr.get_simultaneous(((64, 16, 128), torch.bfloat16))
    mgr.lock()

    ws = cache.logits_workspace()
    assert ws is not None
    assert ws.data_ptr() == q_concat_buf.data_ptr()


def test_logits_view_overflow_and_fallbacks():
    scratch = torch.empty(128, dtype=torch.bfloat16)
    assert glm5_idx._logits_view(None, 2, 32, torch.bfloat16) is None
    assert glm5_idx._logits_view(scratch, 2, 32, torch.float32) is None
    with pytest.raises(RuntimeError, match="exceed reserved workspace"):
        glm5_idx._logits_view(scratch, rows=4, columns=33, dtype=torch.bfloat16)
