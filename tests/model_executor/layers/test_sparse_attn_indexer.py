# SPDX-License-Identifier: Apache-2.0
"""CPU-only tests for the Iluvatar sparse attention indexer CustomOp wrapper."""

from __future__ import annotations

import importlib
import sys
from types import ModuleType, SimpleNamespace
from unittest.mock import patch

import pytest
import torch
from vllm.model_executor.custom_op import op_registry_oot
from vllm.model_executor.layers.sparse_attn_indexer import SparseAttnIndexer
from vllm.utils import torch_utils

import vllm_iluvatar.ilu_register as ilu_register


def _install_fake_ixformer(monkeypatch):
    ixformer = ModuleType("ixformer")
    ixformer.__path__ = []
    inference = ModuleType("ixformer.inference")
    inference.__path__ = []
    functions = ModuleType("ixformer.inference.functions")
    functions.dsa_indexer_mqa_logits_with_kvcache = object()
    functions.dsa_update_topk_indices = object()
    functions.dsa_indexer_mqa_logits_owned = object()
    monkeypatch.setitem(sys.modules, "ixformer", ixformer)
    monkeypatch.setitem(sys.modules, "ixformer.inference", inference)
    monkeypatch.setitem(sys.modules, "ixformer.inference.functions", functions)


def _load_sparse_attn_indexer(monkeypatch):
    _install_fake_ixformer(monkeypatch)
    from vllm_iluvatar import envs as ilu_envs

    ilu_envs.apply()
    return importlib.import_module(
        "vllm_iluvatar.model_executor.layers.sparse_attn_indexer"
    )


def test_int8_query_scores_with_ixinfer(monkeypatch):
    sparse_attn_indexer = _load_sparse_attn_indexer(monkeypatch)
    calls = []

    def ixinfer(*args, **kwargs):
        calls.append((args, kwargs))
        return torch.empty(1)

    def fp8(*args, **kwargs):
        raise AssertionError("int8 query must not use the fp8 logits kernel")

    monkeypatch.setattr(
        sparse_attn_indexer.ixfops, "dsa_indexer_mqa_logits_with_kvcache", ixinfer
    )
    monkeypatch.setattr(
        sparse_attn_indexer.ixfops,
        "dsa_indexer_mqa_logits_with_kvcache_fp8",
        fp8,
        raising=False,
    )

    q = torch.empty((2, 64, 128), dtype=torch.int8)
    kv_cache = torch.empty((1, 64, 132), dtype=torch.uint8)
    ks = torch.tensor([0, 0], dtype=torch.int32)
    ke = torch.tensor([4, 8], dtype=torch.int32)
    sparse_attn_indexer._mqa_logits(
        q,
        torch.empty(3, dtype=torch.int32),
        torch.empty(3, dtype=torch.int32),
        kv_cache,
        torch.empty((1, 1), dtype=torch.int32),
        torch.empty((2, 64), dtype=torch.float32),
        cu_seqlen_ks=ks,
        cu_seqlen_ke=ke,
    )

    assert len(calls) == 1
    assert calls[0][1]["backend"] == "ixinfer"
    assert torch.equal(calls[0][1]["valid_lens"], ke - ks)


@pytest.mark.parametrize("legacy_env", [None, "ixformer_native", "ixinfer"])
def test_fp8_score_delegates_selection_to_registry(monkeypatch, legacy_env):
    sparse_attn_indexer = _load_sparse_attn_indexer(monkeypatch)
    if legacy_env is None:
        monkeypatch.delenv("VLLM_ILU_V41_FP8_INDEXER_BACKEND", raising=False)
    else:
        monkeypatch.setenv("VLLM_ILU_V41_FP8_INDEXER_BACKEND", legacy_env)
    calls = []

    def fp8(*args, **kwargs):
        calls.append(kwargs)
        return "fp8"

    monkeypatch.setattr(
        sparse_attn_indexer.ixfops,
        "dsa_indexer_mqa_logits_with_kvcache_fp8",
        fp8,
        raising=False,
    )
    q = torch.empty((2, 32, 128), dtype=torch.float8_e4m3fn)
    result = sparse_attn_indexer._mqa_logits(
        q,
        torch.empty(2, dtype=torch.int32),
        torch.empty(2, dtype=torch.int32),
        torch.empty((1, 64, 132), dtype=torch.uint8),
        torch.empty((1, 1), dtype=torch.int32),
        torch.empty((2, 32)),
        valid_lens=torch.tensor([1, 2], dtype=torch.int32),
        context_lower_bound=1,
    )
    assert result == "fp8"
    assert "backend" not in calls[0]
    assert calls[0]["context_lower_bound"] == 1


def test_bf16_score_keeps_original_backend_selection(monkeypatch):
    sparse_attn_indexer = _load_sparse_attn_indexer(monkeypatch)
    monkeypatch.setattr(
        sparse_attn_indexer.envs, "VLLM_ILU_GLM_DSA_NATIVE_MQA_LOGITS", False
    )
    calls = []

    def bf16(*args, **kwargs):
        calls.append(kwargs)
        return "bf16"

    monkeypatch.setattr(
        sparse_attn_indexer.ixfops, "dsa_indexer_mqa_logits_with_kvcache", bf16
    )
    result = sparse_attn_indexer._mqa_logits(
        torch.empty((1, 64, 128), dtype=torch.bfloat16),
        torch.empty(2, dtype=torch.int32),
        torch.empty(2, dtype=torch.int32),
        torch.empty((1, 64, 128), dtype=torch.bfloat16),
        torch.empty((1, 1), dtype=torch.int32),
        torch.empty((1, 64)),
    )
    assert result == "bf16"
    assert "backend" not in calls[0]


def test_int8_owned_query_uses_backend_neutral_facade(monkeypatch):
    sparse_attn_indexer = _load_sparse_attn_indexer(monkeypatch)
    calls = []
    output = torch.empty((2, 8), dtype=torch.bfloat16)
    extent = torch.zeros(2, dtype=torch.int32)

    def owned(*args, **kwargs):
        calls.append((args, kwargs))
        return args[6]

    monkeypatch.setattr(
        sparse_attn_indexer.ixfops, "dsa_indexer_mqa_logits_owned", owned
    )
    q = torch.empty((2, 32, 128), dtype=torch.int8)
    result = sparse_attn_indexer._mqa_logits(
        q,
        torch.tensor([0, 2], dtype=torch.int32),
        torch.tensor([0, 8], dtype=torch.int32),
        torch.empty((1, 64, 132), dtype=torch.uint8),
        torch.zeros((1, 1), dtype=torch.int32),
        torch.empty((2, 32), dtype=torch.float32),
        owned_logits=output,
        previous_extent=extent,
        cu_seqlen_ks=torch.tensor([0, 0], dtype=torch.int32),
        cu_seqlen_ke=torch.tensor([4, 8], dtype=torch.int32),
        max_q_len=2,
        max_kv_len=8,
    )
    assert result is output
    assert len(calls) == 1
    assert calls[0][0][7] is extent
    assert "backend" not in calls[0][1]
    assert torch.equal(
        calls[0][1]["valid_lens"], torch.tensor([4, 8], dtype=torch.int32)
    )


def test_sparse_attn_indexer_package_is_auto_discovered():
    assert "vllm_iluvatar.model_executor.layers" in ilu_register._OOT_OP_PACKAGES


def test_ilu_sparse_attn_indexer_registers_oot(monkeypatch):
    sparse_attn_indexer = _load_sparse_attn_indexer(monkeypatch)

    assert issubclass(sparse_attn_indexer.IluSparseAttnIndexer, SparseAttnIndexer)
    assert (
        op_registry_oot["SparseAttnIndexer"] is sparse_attn_indexer.IluSparseAttnIndexer
    )


def test_ilu_sparse_attn_indexer_fake_returns_mutated_buffer(monkeypatch):
    sparse_attn_indexer = _load_sparse_attn_indexer(monkeypatch)
    buffer = torch.empty((2, 4), dtype=torch.int32)

    result = sparse_attn_indexer.ilu_sparse_attn_indexer_fake(
        hidden_states=torch.empty((2, 8)),
        k_cache_prefix="layer.0.indexer",
        kv_cache=torch.empty((1, 1, 8)),
        q=torch.empty((2, 1, 8)),
        k=torch.empty((2, 8)),
        weights=torch.empty((2,)),
        topk_tokens=4,
        head_dim=8,
        max_model_len=16,
        total_seq_lens=16,
        topk_indices_buffer=buffer,
        skip_k_cache_insert=False,
    )

    assert result is buffer


def test_ilu_sparse_attn_indexer_fake_requires_output_buffer(monkeypatch):
    sparse_attn_indexer = _load_sparse_attn_indexer(monkeypatch)

    with pytest.raises(AssertionError):
        sparse_attn_indexer.ilu_sparse_attn_indexer_fake(
            hidden_states=torch.empty((2, 8)),
            k_cache_prefix="layer.0.indexer",
            kv_cache=torch.empty((1, 1, 8)),
            q=torch.empty((2, 1, 8)),
            k=torch.empty((2, 8)),
            weights=torch.empty((2,)),
            topk_tokens=4,
            head_dim=8,
            max_model_len=16,
            total_seq_lens=16,
            topk_indices_buffer=None,
            skip_k_cache_insert=False,
        )


@pytest.mark.parametrize(
    "constructor_skip,call_skip", [(False, False), (True, False), (False, True)]
)
@pytest.mark.parametrize("encode_layer_names", [False, True])
def test_ilu_sparse_attn_indexer_forward_cuda_calls_registered_op(
    monkeypatch,
    default_vllm_config,
    constructor_skip,
    call_skip,
    encode_layer_names,
):
    monkeypatch.setattr(torch_utils, "_USE_LAYERNAME", encode_layer_names)
    sparse_attn_indexer = _load_sparse_attn_indexer(monkeypatch)
    calls = []
    output = torch.empty((2, 4), dtype=torch.int32)

    def fake_op(*args):
        calls.append(args)
        return output

    k_cache = SimpleNamespace(
        prefix="model.layers.0.self_attn.indexer",
        kv_cache=object(),
    )
    topk_indices_buffer = torch.empty((2, 4), dtype=torch.int32)
    layer = sparse_attn_indexer.IluSparseAttnIndexer(
        k_cache=k_cache,
        quant_block_size=128,
        scale_fmt="ue8m0",
        topk_tokens=4,
        head_dim=8,
        max_model_len=16,
        max_total_seq_len=32,
        topk_indices_buffer=topk_indices_buffer,
        skip_k_cache_insert=constructor_skip,
    )

    hidden_states = torch.empty((2, 8))
    q = torch.empty((2, 1, 8))
    k = torch.empty((2, 8))
    weights = torch.empty((2,))

    with patch.object(torch.ops.vllm, "ilu_sparse_attn_indexer", fake_op, create=True):
        result = layer.forward_cuda(
            hidden_states, q, k, weights, skip_k_cache_insert=call_skip
        )

    assert result is output
    assert len(calls) == 1
    args = calls[0]
    assert args[0] is hidden_states
    assert isinstance(args[1], str)
    assert args[1] == k_cache.prefix
    assert args[2] is k_cache.kv_cache
    assert args[3] is q
    assert args[4] is k
    assert args[5] is weights
    assert args[6:10] == (4, 8, 16, 32)
    assert args[10] is topk_indices_buffer
    assert args[11] is (constructor_skip or call_skip)


def test_indexer_logits_and_topk_skips_fused_mqa_topk_by_default(monkeypatch):
    sparse_attn_indexer = _load_sparse_attn_indexer(monkeypatch)
    monkeypatch.delenv("VLLM_ILU_FUSED_FP8_INDEXER_MQA_TOPK", raising=False)
    monkeypatch.setenv("VLLM_ILU_SKIP_FP8_INDEXER_EXTERIOR_FILL", "1")

    def _modern_fp8_mqa(*a, **kw):
        """FP8 MQA logits supporting empty int32[0] skip-exterior sentinel."""

    monkeypatch.setattr(
        sparse_attn_indexer.ixfops,
        "dsa_indexer_mqa_logits_with_kvcache_fp8",
        _modern_fp8_mqa,
        raising=False,
    )

    fused_calls = []
    mqa_calls = []
    topk_calls = []

    monkeypatch.setattr(
        sparse_attn_indexer,
        "indexer_mqa_topk_fp8",
        lambda *a, **kw: fused_calls.append(kw),
    )
    monkeypatch.setattr(
        sparse_attn_indexer,
        "_mqa_logits",
        lambda *a, **kw: (mqa_calls.append(kw), torch.zeros((2, 4)))[1],
    )
    monkeypatch.setattr(
        sparse_attn_indexer.ixfops,
        "dsa_update_topk_indices",
        lambda *a, **kw: topk_calls.append(kw),
        raising=False,
    )

    kwargs = dict(
        candidate_blocks=None,
        candidate_block_size=8,
        candidate_write=False,
        q=torch.zeros((2, 4, 128), dtype=torch.float8_e4m3fn),
        cu_seqlens_q=torch.tensor([0, 1, 2], dtype=torch.int32),
        cu_seqlens_kv=torch.tensor([0, 4, 8], dtype=torch.int32),
        kv_cache=torch.zeros((1, 64, 132), dtype=torch.uint8),
        block_table=torch.zeros((2, 1), dtype=torch.int32),
        weights=torch.ones((2, 4), dtype=torch.float32),
        cu_seqlen_ks=torch.zeros((2,), dtype=torch.int32),
        cu_seqlen_ke=torch.full((2,), 4, dtype=torch.int32),
        topk_tokens=2048,
        topk_indices_buffer=torch.zeros((2, 2048), dtype=torch.int32),
        max_q_len=1,
        max_kv_len=4,
        max_context_len=4,
        valid_lens=torch.full((2,), 4, dtype=torch.int32),
        token_start=0,
        token_end=2,
        is_prefill=False,
        dcp_world_size=1,
    )

    # Auto default with topk=2048 (GLM-5.4): 2-step deterministic path + empty int32[0] sentinel.
    sparse_attn_indexer._indexer_logits_and_topk(**kwargs)
    assert len(fused_calls) == 0
    assert len(mqa_calls) == 1
    assert len(topk_calls) == 1
    pe = mqa_calls[0]["previous_extent"]
    assert pe is not None and pe.numel() == 0 and pe.dtype == torch.int32

    # Auto default with topk=512 (DeepSeek-V4.1): preserves fused indexer_mqa_topk_fp8.
    v41_kwargs = dict(
        kwargs,
        topk_tokens=512,
        topk_indices_buffer=torch.zeros((2, 512), dtype=torch.int32),
    )
    sparse_attn_indexer._indexer_logits_and_topk(**v41_kwargs)
    assert len(fused_calls) == 1

    # Disabling skip-exterior passes previous_extent=None.
    monkeypatch.setenv("VLLM_ILU_SKIP_FP8_INDEXER_EXTERIOR_FILL", "0")
    sparse_attn_indexer._indexer_logits_and_topk(**kwargs)
    assert mqa_calls[1]["previous_extent"] is None

    # INT8 query on uint8 kv_cache must never receive empty FP8 previous_extent sentinel.
    monkeypatch.setenv("VLLM_ILU_SKIP_FP8_INDEXER_EXTERIOR_FILL", "1")
    int8_kwargs = dict(kwargs, q=torch.zeros((2, 4, 128), dtype=torch.int8))
    sparse_attn_indexer._indexer_logits_and_topk(**int8_kwargs)
    assert mqa_calls[2]["previous_extent"] is None

    # Older ixformer without skip-exterior support falls back to previous_extent=None.
    def _legacy_fp8_mqa(*a, **kw):
        """Legacy FP8 MQA logits requiring previous_extent[q_tokens]."""

    monkeypatch.setattr(
        sparse_attn_indexer.ixfops,
        "dsa_indexer_mqa_logits_with_kvcache_fp8",
        _legacy_fp8_mqa,
        raising=False,
    )
    sparse_attn_indexer._indexer_logits_and_topk(**kwargs)
    assert mqa_calls[3]["previous_extent"] is None

    # Stripped docstring (e.g. python -OO) and missing op must fail CLOSED.
    def _nodoc_fp8_mqa(*a, **kw):
        pass

    monkeypatch.setattr(
        sparse_attn_indexer.ixfops,
        "dsa_indexer_mqa_logits_with_kvcache_fp8",
        _nodoc_fp8_mqa,
        raising=False,
    )
    assert sparse_attn_indexer._fp8_mqa_supports_skip_exterior() is False
    monkeypatch.setattr(
        sparse_attn_indexer.ixfops,
        "dsa_indexer_mqa_logits_with_kvcache_fp8",
        None,
        raising=False,
    )
    assert sparse_attn_indexer._fp8_mqa_supports_skip_exterior() is False

    # Explicit opt-in enables fused indexer_mqa_topk_fp8 even for topk=2048.
    monkeypatch.setenv("VLLM_ILU_FUSED_FP8_INDEXER_MQA_TOPK", "1")
    sparse_attn_indexer._indexer_logits_and_topk(**kwargs)
    assert len(fused_calls) == 2


@pytest.mark.parametrize("dcp_world_size", [2, 4])
@pytest.mark.parametrize("cp_interleave", [1, 64])
@pytest.mark.parametrize("score_dtype", [torch.bfloat16, torch.float16, torch.float32])
def test_merge_dcp_topk_global_ilu_compact_soa_exact_parity(
    monkeypatch, cuda_device, dcp_world_size, cp_interleave, score_dtype
):
    """Verify compact 16-bit SoA and FP32 DCP global top-k merge parity."""
    import vllm.distributed as vllm_dist

    from vllm_iluvatar.model_executor.layers import sparse_attn_indexer

    torch.manual_seed(1234)
    num_tokens = 6
    topk = 256
    local_len = 512

    rank_logits = [
        torch.randn((num_tokens, local_len), dtype=score_dtype, device=cuda_device)
        for _ in range(dcp_world_size)
    ]
    # Simulate one empty-context rank (logits=None) on rank 1 when dcp=2 on row 0..5?
    # Keep normal scores here and exercise partial -1 local_idx padding on row 0.
    rank_local_topk = []
    for r in range(dcp_world_size):
        idx = torch.topk(rank_logits[r].float(), topk, dim=-1).indices.to(torch.int32)
        idx[0, topk // 2 :] = -1
        rank_local_topk.append(idx)

    # Precompute expected global (score, gid) per row from all ranks.
    all_scores_ref = []
    all_gids_ref = []
    for r in range(dcp_world_size):
        idx = rank_local_topk[r]
        valid = idx >= 0
        safe_idx = idx.clamp(min=0).long()
        sc = rank_logits[r].gather(1, safe_idx).float()
        sc = torch.where(valid, sc, torch.full_like(sc, float("-inf")))
        if cp_interleave == 1:
            gid = torch.where(valid, idx * dcp_world_size + r, torch.full_like(idx, -1))
        else:
            group = dcp_world_size * cp_interleave
            gid = torch.where(
                valid,
                (idx // cp_interleave) * group
                + r * cp_interleave
                + (idx % cp_interleave),
                torch.full_like(idx, -1),
            )
        all_scores_ref.append(sc)
        all_gids_ref.append(gid)
    merged_scores_ref = torch.cat(all_scores_ref, dim=1)
    merged_gids_ref = torch.cat(all_gids_ref, dim=1)

    # First run each rank's pack independently via a fake DCP group that gathers all ranks.
    packed_by_rank = [None] * dcp_world_size

    class _CaptureGroup:
        def __init__(self, r):
            self.r = r

        def all_gather(self, tensor, dim=0):
            assert dim == 0
            packed_by_rank[self.r] = tensor.clone()
            return torch.cat([tensor] * dcp_world_size, dim=0)

    # Capture each rank's packed tensor.
    for r in range(dcp_world_size):
        monkeypatch.setattr(vllm_dist, "get_dcp_group", lambda _r=r: _CaptureGroup(_r))
        buf = rank_local_topk[r].clone()
        sparse_attn_indexer._merge_dcp_topk_global_ilu(
            rank_logits[r],
            buf,
            topk,
            dcp_rank=r,
            dcp_world_size=dcp_world_size,
            cp_interleave=cp_interleave,
        )

    # Verify compact 16-bit payload is 25% smaller than FP32 AoS.
    if score_dtype in (torch.bfloat16, torch.float16):
        assert packed_by_rank[0].shape == (num_tokens, topk // 2 + topk)
    else:
        assert packed_by_rank[0].shape == (num_tokens, topk, 2)

    gathered_real = torch.cat(packed_by_rank, dim=0)

    class _ReplayGroup:
        def all_gather(self, tensor, dim=0):
            assert dim == 0
            assert tensor.shape == packed_by_rank[0].shape
            return gathered_real

    monkeypatch.setattr(vllm_dist, "get_dcp_group", lambda: _ReplayGroup())
    out_buf = rank_local_topk[0].clone()
    sparse_attn_indexer._merge_dcp_topk_global_ilu(
        rank_logits[0],
        out_buf,
        topk,
        dcp_rank=0,
        dcp_world_size=dcp_world_size,
        cp_interleave=cp_interleave,
    )

    for row in range(num_tokens):
        valid_gids = out_buf[row][out_buf[row] >= 0]
        assert torch.unique(valid_gids).numel() == valid_gids.numel()
        # Map returned gids back to their scores in merged_scores_ref.
        gid_to_score = {
            int(g): float(s)
            for g, s in zip(
                merged_gids_ref[row].tolist(), merged_scores_ref[row].tolist()
            )
            if g >= 0
        }
        got_scores = sorted(
            [
                gid_to_score[int(g)] if int(g) >= 0 else float("-inf")
                for g in out_buf[row].tolist()
            ],
            reverse=True,
        )
        ref_scores = sorted(
            torch.topk(merged_scores_ref[row], topk).values.tolist(),
            reverse=True,
        )
        assert got_scores == ref_scores


def test_merge_dcp_topk_global_ilu_empty_local_shard_soa(monkeypatch, cuda_device):
    """Empty DCP rank (logits=None) matches non-empty rank's compact 16-bit SoA shape."""
    import vllm.distributed as vllm_dist

    from vllm_iluvatar.model_executor.layers import sparse_attn_indexer

    torch.manual_seed(42)
    num_tokens, topk, local_len = 4, 128, 256
    logits_r0 = torch.randn(
        (num_tokens, local_len), dtype=torch.bfloat16, device=cuda_device
    )
    topk_r0 = torch.topk(logits_r0.float(), topk, dim=-1).indices.to(torch.int32)
    topk_r1 = torch.full((num_tokens, topk), -1, dtype=torch.int32, device=cuda_device)

    empty_dtype = sparse_attn_indexer._dcp_empty_score_dtype(
        torch.empty((1,), dtype=torch.int8, device=cuda_device),
        torch.empty((1,), dtype=torch.int8, device=cuda_device),
    )
    assert empty_dtype is torch.bfloat16

    packed_by_rank = [None, None]

    class _Cap:
        def __init__(self, r):
            self.r = r

        def all_gather(self, t, dim=0):
            packed_by_rank[self.r] = t.clone()
            return torch.cat([t, t], dim=0)

    monkeypatch.setattr(vllm_dist, "get_dcp_group", lambda: _Cap(0))
    sparse_attn_indexer._merge_dcp_topk_global_ilu(
        logits_r0, topk_r0.clone(), topk, dcp_rank=0, dcp_world_size=2, cp_interleave=1
    )
    monkeypatch.setattr(vllm_dist, "get_dcp_group", lambda: _Cap(1))
    sparse_attn_indexer._merge_dcp_topk_global_ilu(
        None,
        topk_r1.clone(),
        topk,
        dcp_rank=1,
        dcp_world_size=2,
        cp_interleave=1,
        score_dtype=empty_dtype,
    )
    assert (
        packed_by_rank[0].shape
        == packed_by_rank[1].shape
        == (num_tokens, topk // 2 + topk)
    )

    gathered = torch.cat(packed_by_rank, dim=0)

    class _Replay:
        def all_gather(self, t, dim=0):
            return gathered

    monkeypatch.setattr(vllm_dist, "get_dcp_group", lambda: _Replay())
    out = topk_r1.clone()
    sparse_attn_indexer._merge_dcp_topk_global_ilu(
        None,
        out,
        topk,
        dcp_rank=1,
        dcp_world_size=2,
        cp_interleave=1,
        score_dtype=empty_dtype,
    )
    assert torch.equal(out.sort(dim=-1).values, (topk_r0 * 2).sort(dim=-1).values)
