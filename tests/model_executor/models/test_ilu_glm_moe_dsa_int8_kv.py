# SPDX-License-Identifier: Apache-2.0
"""CPU-only tests for GLM-5.3 ivcore11 INT8 KV (624B) + INT8 Indexer (132B)."""

from __future__ import annotations

from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch
from vllm.v1.kv_cache_interface import (
    KVCacheConfig,
    KVCacheGroupSpec,
    MLAAttentionSpec,
    SparseCacheRole,
    UniformTypeKVCacheSpecs,
)

from vllm_iluvatar.distributed.kv_transfer.kv_connector.v1.ilu_mooncake.layout import (
    compute_store_topology_namespace,
)
from vllm_iluvatar.models.glm_moe_dsa import attention as attn_mod
from vllm_iluvatar.v1.attention.backends.mla import ilu_indexer as idx_mod
from vllm_iluvatar.v1.attention.backends.mla.ilu_flashmla_sparse import (
    IluFlashMLASparseBackend,
)
from vllm_iluvatar.v1.attention.backends.mla.index_group import (
    GLM_DSA_INT8_ROW_BYTES,
    PACKED_INT8_LAYOUT,
    hisparse_register_layout,
)


def _make_vllm_config(
    *,
    cache_dtype: str = "auto",
    block_size: int = 64,
    pcp_size: int = 1,
    dcp_size: int = 1,
    hisparse_config=None,
):
    hf = SimpleNamespace(
        model_type="glm_moe_dsa",
        architectures=["GlmMoeDsaForCausalLM"],
        num_hidden_layers=78,
        index_n_heads=32,
    )
    return SimpleNamespace(
        cache_config=SimpleNamespace(block_size=block_size, cache_dtype=cache_dtype),
        scheduler_config=SimpleNamespace(max_num_batched_tokens=64),
        model_config=SimpleNamespace(
            max_model_len=4096,
            hf_config=hf,
            hf_text_config=hf,
        ),
        parallel_config=SimpleNamespace(
            tensor_parallel_size=2,
            pipeline_parallel_size=1,
            prefill_context_parallel_size=pcp_size,
            decode_context_parallel_size=dcp_size,
        ),
        compilation_config=SimpleNamespace(static_forward_context={}),
        attention_config=SimpleNamespace(hisparse_config=hisparse_config),
    )


def _make_int8_sparse_mla(
    monkeypatch,
    *,
    num_heads: int = 32,
    cache_dtype: str = "auto",
    int8_env: bool = True,
    is_ivcore30: bool = False,
    pcp_size: int = 1,
    dcp_size: int = 1,
    kv_lora_rank: int = 512,
    qk_rope_head_dim: int = 64,
    has_quant_insert: bool = True,
    has_prepare_int8: bool = True,
    is_neox_style: bool = False,
    hisparse_config=None,
    topk_convert_cache=None,
):
    vc = _make_vllm_config(
        cache_dtype=cache_dtype,
        pcp_size=pcp_size,
        dcp_size=dcp_size,
        hisparse_config=hisparse_config,
    )
    monkeypatch.setattr(attn_mod, "get_current_vllm_config", lambda: vc)
    monkeypatch.setattr(
        attn_mod.ilu_envs, "VLLM_ILU_GLM_DSA_INT8_KV", int8_env, raising=False
    )
    monkeypatch.setattr("vllm_iluvatar.ilu_util.arch.is_ivcore30", lambda: is_ivcore30)
    monkeypatch.setattr(
        attn_mod.ixf_ops,
        "glm_dsa_quant_insert_int8",
        Mock() if has_quant_insert else None,
        raising=False,
    )
    monkeypatch.setattr(
        attn_mod.ixf_ops,
        "glm_dsa_prepare_int8",
        Mock() if has_prepare_int8 else None,
        raising=False,
    )
    rotary = SimpleNamespace(is_neox_style=is_neox_style)
    mla = attn_mod.IluGlmMoeDsaSparseMLA(
        num_heads=num_heads,
        scale=1.0,
        qk_nope_head_dim=192,
        qk_rope_head_dim=qk_rope_head_dim,
        v_head_dim=256,
        q_lora_rank=2048,
        kv_lora_rank=kv_lora_rank,
        kv_b_proj=SimpleNamespace(),
        rotary_emb=rotary,
        topk_indices_buffer=torch.zeros((128, 8), dtype=torch.int32),
        cache_config=vc.cache_config,
        quant_config=None,
        prefix="model.layers.0.self_attn.attn",
        topk_convert_cache=topk_convert_cache,
    )
    return mla, vc


# ---------------------------------------------------------------------------
# 1. Spec, layout registration, & init guards
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("cache_dtype", "int8_env"),
    [("auto", True), ("int8_per_token_head", False)],
)
def test_sparse_mla_int8_spec_and_backend_head_sizes(
    monkeypatch, cache_dtype: str, int8_env: bool
):
    assert 624 in IluFlashMLASparseBackend.get_supported_head_sizes()
    assert (
        IluFlashMLASparseBackend.supports_kv_cache_dtype("int8_per_token_head") is True
    )
    assert idx_mod.IluDeepseekV32IndexerBackend.supports_head_size(132) is True
    assert hisparse_register_layout(
        use_fp8_packed=False,
        head_size=576,
        kv_cache_dtype="auto",
        use_int8_packed=True,
    ) == (GLM_DSA_INT8_ROW_BYTES, PACKED_INT8_LAYOUT)

    mla, vc = _make_int8_sparse_mla(
        monkeypatch, cache_dtype=cache_dtype, int8_env=int8_env
    )
    assert mla.use_int8_kv is True
    assert mla.use_int8_prepare_fusion is True

    spec = mla.get_kv_cache_spec(vc)
    assert isinstance(spec, MLAAttentionSpec)
    assert spec.head_size == 624
    assert spec.dtype == torch.uint8
    assert spec.cache_dtype_str == "int8_glm_dsa"
    assert spec.block_stride_alignment == 2496
    assert spec.num_kv_heads == 1


def test_sparse_mla_int8_init_guards(monkeypatch):
    # FP8 + INT8 conflict
    with pytest.raises(ValueError, match="Cannot enable both FP8 KV"):
        _make_int8_sparse_mla(monkeypatch, cache_dtype="fp8", int8_env=True)

    # ivcore30 rejected
    with pytest.raises(ValueError, match="targets ivcore11"):
        _make_int8_sparse_mla(monkeypatch, is_ivcore30=True)

    # PCP > 1 / DCP > 1 rejected (fail closed)
    with pytest.raises(NotImplementedError, match="PCP=1 and DCP=1"):
        _make_int8_sparse_mla(monkeypatch, pcp_size=2)
    with pytest.raises(NotImplementedError, match="PCP=1 and DCP=1"):
        _make_int8_sparse_mla(monkeypatch, dcp_size=2)

    # Geometry guard
    with pytest.raises(ValueError, match="kv_lora_rank=512"):
        _make_int8_sparse_mla(monkeypatch, kv_lora_rank=256)

    # Missing ixformer quant insert op
    with pytest.raises(RuntimeError, match="glm_dsa_quant_insert_int8"):
        _make_int8_sparse_mla(monkeypatch, has_quant_insert=False)

    # NeoX RoPE disables 1-kernel prepare fusion while keeping INT8 KV valid
    mla, _ = _make_int8_sparse_mla(monkeypatch, is_neox_style=True)
    assert mla.use_int8_kv is True
    assert mla.use_int8_prepare_fusion is False


# ---------------------------------------------------------------------------
# 2. Indexer INT8 resolver, cache spec, & fused forward
# ---------------------------------------------------------------------------


@pytest.fixture
def ivcore11_arch(monkeypatch):
    """Pin target architecture to ivcore11 for INT8 CPU tests on any host."""
    monkeypatch.setattr("vllm_iluvatar.ilu_util.arch.is_ivcore30", lambda: False)


def test_glm_moe_dsa_indexer_dtype_resolver(monkeypatch):
    from vllm_iluvatar.ilu_util import arch
    from vllm_iluvatar.models.glm_moe_dsa.kv_compatibility import (
        is_glm_moe_dsa_config,
    )
    from vllm_iluvatar.models.glm_moe_dsa.kv_compatibility import (
        resolve_glm_moe_dsa_indexer_kv_dtype as model_resolve_indexer_dtype,
    )

    # Common ilu_indexer module must not hardcode GLM model predicates (R1).
    assert not hasattr(idx_mod, "is_glm_moe_dsa_config")
    assert not hasattr(idx_mod, "resolve_glm_moe_dsa_indexer_kv_dtype")

    vc = _make_vllm_config()
    assert is_glm_moe_dsa_config(vc) is True

    monkeypatch.setattr(arch, "is_ivcore30", lambda: False)
    monkeypatch.delenv("VLLM_ILU_INDEXER_KV_DTYPE", raising=False)
    assert model_resolve_indexer_dtype() == "bf16"
    assert idx_mod.indexer_kv_dtype_for_config(vc) == "bf16"

    monkeypatch.setenv("VLLM_ILU_INDEXER_KV_DTYPE", "int8")
    assert model_resolve_indexer_dtype() == "int8"
    assert idx_mod.indexer_kv_dtype_for_config(vc) == "int8"

    # ivcore11 preserves BF16 fallback when VLLM_ILU_INDEXER_KV_DTYPE=fp8.
    monkeypatch.setenv("VLLM_ILU_INDEXER_KV_DTYPE", "fp8")
    assert model_resolve_indexer_dtype() == "bf16"
    assert idx_mod.indexer_kv_dtype_for_config(vc) == "bf16"

    # Undeclared model falls back to the common default indexer_kv_dtype().
    undeclared_vc = SimpleNamespace(
        model_config=SimpleNamespace(
            architectures=["OtherCausalLM"],
            hf_text_config=SimpleNamespace(
                model_type="other_model", architectures=["OtherCausalLM"]
            ),
            hf_config=SimpleNamespace(
                model_type="other_model", architectures=["OtherCausalLM"]
            ),
        )
    )
    assert idx_mod.indexer_kv_dtype_for_config(undeclared_vc) == "fp8"

    monkeypatch.setenv("VLLM_ILU_INDEXER_KV_DTYPE", "fp4")
    with pytest.raises(ValueError, match="bf16.*fp8.*int8"):
        model_resolve_indexer_dtype()

    monkeypatch.setattr(arch, "is_ivcore30", lambda: True)
    monkeypatch.setenv("VLLM_ILU_INDEXER_KV_DTYPE", "fp8")
    assert model_resolve_indexer_dtype() == "fp8"
    assert idx_mod.indexer_kv_dtype_for_config(vc) == "fp8"

    monkeypatch.setenv("VLLM_ILU_INDEXER_KV_DTYPE", "int8")
    with pytest.raises(ValueError, match="bf16.*fp8"):
        model_resolve_indexer_dtype()


def test_glm_moe_dsa_ivcore11_fp8_indexer_consistent_across_model_builder_and_mooncake(
    monkeypatch, default_vllm_config, ivcore11_arch
):
    """ivcore11 with VLLM_ILU_INDEXER_KV_DTYPE=fp8 must fall back to BF16 everywhere."""
    monkeypatch.setenv("VLLM_ILU_INDEXER_KV_DTYPE", "fp8")

    class _DummyProj(torch.nn.Module):
        def __init__(self, out_dim: int):
            super().__init__()
            self.out_dim = out_dim
            self.register_buffer("weight", torch.empty(0, dtype=torch.float32))

        def forward(self, x):
            return torch.randn(x.shape[0], self.out_dim, dtype=torch.bfloat16), None

    monkeypatch.setattr(
        attn_mod, "ReplicatedLinear", lambda _in, out, **kw: _DummyProj(out)
    )
    monkeypatch.setattr(
        attn_mod,
        "MergedColumnParallelLinear",
        lambda _in, outs, **kw: _DummyProj(sum(outs)),
    )
    monkeypatch.setattr(idx_mod, "get_max_prefill_buffer_size", lambda _: 64)
    monkeypatch.setattr(idx_mod, "num_compute_units", lambda _dev: 16)

    vc = _make_vllm_config(pcp_size=1, dcp_size=1)
    vc.speculative_config = None
    vc.scheduler_config = SimpleNamespace(
        max_num_batched_tokens=64,
        max_num_seqs=4,
    )
    monkeypatch.setattr(attn_mod, "get_current_vllm_config", lambda: vc)

    cfg = SimpleNamespace(
        index_topk=4, index_n_heads=32, index_head_dim=128, qk_rope_head_dim=64
    )
    indexer = attn_mod.IluGlmMoeDsaIndexer(
        vc,
        cfg,
        6144,
        2048,
        None,
        vc.cache_config,
        torch.zeros((4, 4), dtype=torch.int32),
        prefix="model.layers.0.self_attn.indexer",
    )
    assert indexer.indexer_kv_dtype == "bf16"
    assert indexer.use_fp8_indexer is False
    assert indexer.use_int8_indexer is False
    k_spec = indexer.k_cache.get_kv_cache_spec(vc)
    assert k_spec.head_size == 128
    assert k_spec.dtype == torch.bfloat16

    builder = idx_mod.IluDeepseekV32IndexerMetadataBuilder(
        kv_cache_spec=k_spec,
        layer_names=["model.layers.0.self_attn.indexer.k_cache"],
        vllm_config=vc,
        device=torch.device("cpu"),
    )
    assert builder._prefill_logits_elem_bytes == 4
    assert builder._prefill_subchunk_q_align == 1

    kv_cfg = KVCacheConfig(
        num_blocks=8,
        kv_cache_tensors=[],
        kv_cache_groups=[
            KVCacheGroupSpec(["model.layers.0.self_attn.indexer.k_cache"], k_spec)
        ],
    )
    fp8_fallback_ns = compute_store_topology_namespace(vc, kv_cfg, hash_block_size=64)
    monkeypatch.setenv("VLLM_ILU_INDEXER_KV_DTYPE", "bf16")
    bf16_ns = compute_store_topology_namespace(vc, kv_cfg, hash_block_size=64)
    assert fp8_fallback_ns == bf16_ns


def test_indexer_int8_cache_spec_pcp_guard_and_forward(
    monkeypatch, default_vllm_config, ivcore11_arch
):
    tokens = 6
    monkeypatch.setenv("VLLM_ILU_INDEXER_KV_DTYPE", "int8")

    q_op = Mock(
        return_value=(
            torch.zeros((tokens, 32, 128), dtype=torch.int8),
            torch.ones((tokens, 32), dtype=torch.float32),
        )
    )
    k_op = Mock()
    monkeypatch.setattr(
        attn_mod.ixf_ops, "glm_dsa_indexer_q_rope_int8_weights", q_op, raising=False
    )
    monkeypatch.setattr(
        attn_mod.ixf_ops, "glm_dsa_indexer_k_norm_rope_int8_cache", k_op, raising=False
    )
    monkeypatch.setattr(
        torch.ops,
        "_ixformer_C",
        SimpleNamespace(
            glm_dsa_indexer_q_rope_int8_weights=q_op,
            glm_dsa_indexer_k_norm_rope_int8_cache=k_op,
        ),
    )

    class _DummyProj(torch.nn.Module):
        def __init__(self, out_dim: int):
            super().__init__()
            self.out_dim = out_dim
            self.register_buffer("weight", torch.empty(0, dtype=torch.float32))

        def forward(self, x):
            return torch.randn(x.shape[0], self.out_dim, dtype=torch.bfloat16), None

    monkeypatch.setattr(
        attn_mod, "ReplicatedLinear", lambda _in, out, **kw: _DummyProj(out)
    )
    monkeypatch.setattr(
        attn_mod,
        "MergedColumnParallelLinear",
        lambda _in, outs, **kw: _DummyProj(sum(outs)),
    )
    monkeypatch.setattr(idx_mod, "get_max_prefill_buffer_size", lambda _: 64)

    cfg = SimpleNamespace(
        index_topk=4, index_n_heads=32, index_head_dim=128, qk_rope_head_dim=64
    )

    # PCP > 1 must fail closed
    vc_pcp = _make_vllm_config(pcp_size=2)
    monkeypatch.setattr(attn_mod, "get_current_vllm_config", lambda: vc_pcp)
    with pytest.raises(NotImplementedError, match="PCP=1 and DCP=1"):
        attn_mod.IluGlmMoeDsaIndexer(
            vc_pcp,
            cfg,
            6144,
            2048,
            None,
            vc_pcp.cache_config,
            torch.zeros((tokens, 4), dtype=torch.int32),
            prefix="model.layers.0.self_attn.indexer",
        )

    # PCP = 1 builds 132B uint8 int8_indexer cache & runs fused INT8 prepare
    vc = _make_vllm_config(pcp_size=1)
    monkeypatch.setattr(attn_mod, "get_current_vllm_config", lambda: vc)
    indexer = attn_mod.IluGlmMoeDsaIndexer(
        vc,
        cfg,
        6144,
        2048,
        None,
        vc.cache_config,
        torch.zeros((tokens, 4), dtype=torch.int32),
        prefix="model.layers.0.self_attn.indexer",
    )
    assert indexer.use_int8_indexer is True
    assert indexer.use_prepare_fusion is False
    assert indexer.scale_fmt == "None"

    k_spec = indexer.k_cache.get_kv_cache_spec(vc)
    assert k_spec.head_size == 132
    assert k_spec.dtype == torch.uint8
    assert k_spec.cache_dtype_str == "int8_indexer"
    assert k_spec.cache_role == SparseCacheRole.INDEXER
    assert k_spec.block_stride_alignment is None

    indexer.k_cache.kv_cache = torch.zeros((4, 64, 132), dtype=torch.uint8)
    slots = torch.tensor([0, 1, 2, -1, 4, 5], dtype=torch.int32)
    monkeypatch.setattr(
        attn_mod,
        "get_forward_context",
        lambda: SimpleNamespace(
            attn_metadata={indexer.k_cache.prefix: SimpleNamespace(slot_mapping=slots)}
        ),
    )
    recorded = {}

    def _fake_indexer_op(h, q_in, k_in, w_in, skip_k_cache_insert=False):
        recorded["q_dtype"] = q_in.dtype
        recorded["k_in"] = k_in
        recorded["w_dtype"] = w_in.dtype
        recorded["skip"] = skip_k_cache_insert
        return indexer.topk_indices_buffer

    indexer.indexer_op._forward_method = _fake_indexer_op
    rotary = SimpleNamespace(
        is_neox_style=False,
        cos_sin_cache=torch.ones((64, 64), dtype=torch.float32),
    )
    hidden = torch.randn((tokens, 6144), dtype=torch.bfloat16)
    positions = torch.arange(tokens, dtype=torch.int32)
    indexer(hidden, hidden, positions, rotary)

    assert q_op.call_count == 1
    assert k_op.call_count == 1
    k_args = k_op.call_args[0]
    assert k_args[1].dtype == torch.float32 and k_args[1].is_contiguous()
    assert k_args[2].dtype == torch.float32 and k_args[2].is_contiguous()
    assert k_args[3].dtype == torch.int64
    assert k_args[6].dtype == torch.int64
    assert recorded == {
        "q_dtype": torch.int8,
        "k_in": None,
        "w_dtype": torch.float32,
        "skip": True,
    }


def test_indexer_int8_k_norm_fp32_never_caches_during_cudagraph_capture(
    monkeypatch, default_vllm_config, ivcore11_arch
):
    """Finding #1: never cache graph-private k_norm buffers during capture; materialize in dummy run."""
    tokens = 4
    monkeypatch.setenv("VLLM_ILU_INDEXER_KV_DTYPE", "int8")
    q_op = Mock(
        return_value=(
            torch.zeros((tokens, 32, 128), dtype=torch.int8),
            torch.ones((tokens, 32), dtype=torch.float32),
        )
    )
    k_op = Mock()
    monkeypatch.setattr(
        attn_mod.ixf_ops, "glm_dsa_indexer_q_rope_int8_weights", q_op, raising=False
    )
    monkeypatch.setattr(
        attn_mod.ixf_ops, "glm_dsa_indexer_k_norm_rope_int8_cache", k_op, raising=False
    )
    monkeypatch.setattr(
        torch.ops,
        "_ixformer_C",
        SimpleNamespace(
            glm_dsa_indexer_q_rope_int8_weights=q_op,
            glm_dsa_indexer_k_norm_rope_int8_cache=k_op,
        ),
    )

    class _DummyProj(torch.nn.Module):
        def __init__(self, out_dim: int):
            super().__init__()
            self.out_dim = out_dim
            self.register_buffer("weight", torch.empty(0, dtype=torch.float32))

        def forward(self, x):
            return torch.randn(x.shape[0], self.out_dim, dtype=torch.bfloat16), None

    monkeypatch.setattr(
        attn_mod, "ReplicatedLinear", lambda _in, out, **kw: _DummyProj(out)
    )
    monkeypatch.setattr(
        attn_mod,
        "MergedColumnParallelLinear",
        lambda _in, outs, **kw: _DummyProj(sum(outs)),
    )
    monkeypatch.setattr(idx_mod, "get_max_prefill_buffer_size", lambda _: 64)
    vc = _make_vllm_config(pcp_size=1)
    monkeypatch.setattr(attn_mod, "get_current_vllm_config", lambda: vc)
    cfg = SimpleNamespace(
        index_topk=4, index_n_heads=32, index_head_dim=128, qk_rope_head_dim=64
    )
    indexer = attn_mod.IluGlmMoeDsaIndexer(
        vc,
        cfg,
        6144,
        2048,
        None,
        vc.cache_config,
        torch.zeros((tokens, 4), dtype=torch.int32),
        prefix="model.layers.0.self_attn.indexer",
    )
    indexer.k_norm.to(dtype=torch.bfloat16)
    indexer.k_cache.kv_cache = torch.zeros((2, 64, 132), dtype=torch.uint8)
    indexer.indexer_op._forward_method = lambda *a, **k: indexer.topk_indices_buffer
    rotary = SimpleNamespace(
        is_neox_style=False,
        cos_sin_cache=torch.ones((64, 64), dtype=torch.float32),
    )
    hidden = torch.randn((tokens, 6144), dtype=torch.bfloat16)
    positions = torch.arange(tokens, dtype=torch.int64)
    slots = torch.arange(tokens, dtype=torch.int64)

    # (a) If first call occurs under CUDA-graph capture, do NOT persist cache on self.
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: True)
    monkeypatch.setattr(
        attn_mod,
        "get_forward_context",
        lambda: SimpleNamespace(
            attn_metadata={indexer.k_cache.prefix: SimpleNamespace(slot_mapping=slots)}
        ),
    )
    indexer(hidden, hidden, positions, rotary)
    assert indexer._k_norm_w_fp32 is None
    assert indexer._k_norm_b_fp32 is None
    assert k_op.call_count == 1
    assert k_op.call_args[0][1].dtype == torch.float32

    # (b) Metadata-free eager dummy run materializes fp32 k_norm cache outside capture.
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
    monkeypatch.setattr(
        attn_mod, "get_forward_context", lambda: SimpleNamespace(attn_metadata=None)
    )
    indexer(hidden, hidden, positions, rotary)
    assert indexer._k_norm_w_fp32 is not None
    assert indexer._k_norm_b_fp32 is not None
    w_ptr = indexer._k_norm_w_fp32.data_ptr()

    # (c) Subsequent capture reuses the normal-pool cached fp32 buffer.
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: True)
    monkeypatch.setattr(
        attn_mod,
        "get_forward_context",
        lambda: SimpleNamespace(
            attn_metadata={indexer.k_cache.prefix: SimpleNamespace(slot_mapping=slots)}
        ),
    )
    indexer(hidden, hidden, positions, rotary)
    assert k_op.call_args[0][1].data_ptr() == w_ptr


# ---------------------------------------------------------------------------
# 3. Prefill scratch policy (temporary + dummy-run peak-accounted hard cap + OOM guard)
# ---------------------------------------------------------------------------


def test_int8_prefill_scratch_is_temporary_and_hard_capped(monkeypatch):
    assert not hasattr(attn_mod, "_INT8_PREFILL_BF16_SCRATCH")
    dev = torch.device("cpu")

    # limit_mb == 0 forces zero-scratch fallback
    monkeypatch.setattr(
        attn_mod.ilu_envs, "VLLM_ILU_GLM_DSA_INT8_PREFILL_SCRATCH_MB", 0, raising=False
    )
    assert attn_mod._alloc_int8_prefill_bf16_scratch(dev, 64) is None

    # total_rows <= 0 returns empty (0, 576) bf16
    empty_buf = attn_mod._alloc_int8_prefill_bf16_scratch(dev, 0)
    assert empty_buf is not None
    assert empty_buf.shape == (0, 576)
    assert empty_buf.dtype == torch.bfloat16

    # limit_mb == 16 -> ~14,563 rows max; allocates exact shape without persistent cache
    monkeypatch.setattr(
        attn_mod.ilu_envs, "VLLM_ILU_GLM_DSA_INT8_PREFILL_SCRATCH_MB", 16, raising=False
    )
    buf1 = attn_mod._alloc_int8_prefill_bf16_scratch(dev, 1024)
    assert buf1 is not None
    assert buf1.shape == (1024, 576)
    assert buf1.dtype == torch.bfloat16

    buf2 = attn_mod._alloc_int8_prefill_bf16_scratch(dev, 4096)
    assert buf2 is not None
    assert buf2.shape == (4096, 576)

    # Demand exceeding 16 MiB hard cap returns None cleanly
    over_rows = (16 * 1024 * 1024 // (576 * 2)) + 64
    assert attn_mod._alloc_int8_prefill_bf16_scratch(dev, over_rows) is None


def test_int8_prefill_scratch_cuda_cached_fast_path_headroom_and_oom(monkeypatch):
    monkeypatch.setattr(
        attn_mod.ilu_envs,
        "VLLM_ILU_GLM_DSA_INT8_PREFILL_SCRATCH_MB",
        320,
        raising=False,
    )

    class _FakeCudaDevice:
        type = "cuda"

    fake_dev = _FakeCudaDevice()

    # (a) Steady-state fast path: PyTorch caching allocator already holds >= need_bytes
    #     -> skips mem_get_info and empty_cache completely (zero sync, zero cudaMalloc).
    mem_info_mock = Mock(side_effect=AssertionError("should not query mem_get_info"))
    empty_cache_mock = Mock(side_effect=AssertionError("should not call empty_cache"))
    monkeypatch.setattr(torch.cuda, "mem_get_info", mem_info_mock)
    monkeypatch.setattr(torch.cuda, "empty_cache", empty_cache_mock)
    monkeypatch.setattr(torch.cuda, "memory_reserved", lambda _d: 64 * 1024 * 1024)
    monkeypatch.setattr(torch.cuda, "memory_allocated", lambda _d: 0)
    allocated_shapes = []

    def _fake_empty(shape, dtype=None, device=None):
        allocated_shapes.append(shape)
        return torch.zeros((4, 576), dtype=torch.bfloat16)

    monkeypatch.setattr(torch, "empty", _fake_empty)
    out_fast = attn_mod._alloc_int8_prefill_bf16_scratch(fake_dev, 1024)
    assert out_fast is not None
    assert allocated_shapes == [(1024, 576)]
    assert mem_info_mock.call_count == 0
    assert empty_cache_mock.call_count == 0

    # (b) Tight VRAM (cached_unused=0, only 128 MiB free < 256 MiB headroom) -> skip
    allocated_shapes.clear()
    monkeypatch.setattr(
        torch.cuda,
        "mem_get_info",
        lambda _d: (128 * 1024 * 1024, 32 * 1024**3),
    )
    monkeypatch.setattr(torch.cuda, "memory_reserved", lambda _d: 0)
    monkeypatch.setattr(torch.cuda, "memory_allocated", lambda _d: 0)
    assert attn_mod._alloc_int8_prefill_bf16_scratch(fake_dev, 1024) is None
    assert allocated_shapes == []

    # (c) Enough reported VRAM, but torch.empty raises OutOfMemoryError -> caught
    monkeypatch.setattr(
        torch.cuda,
        "mem_get_info",
        lambda _d: (4 * 1024**3, 32 * 1024**3),
    )

    def _oom_empty(*_args, **_kwargs):
        raise torch.cuda.OutOfMemoryError("simulated OOM")

    monkeypatch.setattr(torch, "empty", _oom_empty)
    assert attn_mod._alloc_int8_prefill_bf16_scratch(fake_dev, 1024) is None


def test_int8_prefill_scratch_reclaims_cache_before_driver_alloc(monkeypatch):
    """When cached_unused < need_bytes and driver free is fragmented, reclaim once and re-check."""
    monkeypatch.setattr(
        attn_mod.ilu_envs,
        "VLLM_ILU_GLM_DSA_INT8_PREFILL_SCRATCH_MB",
        320,
        raising=False,
    )

    class _FakeCudaDevice:
        type = "cuda"

    fake_dev = _FakeCudaDevice()
    reclaimed = {"called": False}

    def _mem_info(_d):
        # 200000 rows ≈ 219.7 MiB. Before empty_cache: 350 MiB free + 150 MiB cached -> available 244 MiB.
        # After empty_cache: 500 MiB free + 0 cached -> available 244 MiB >= 219.7 MiB.
        free_mb = 500 if reclaimed["called"] else 350
        return (free_mb * 1024 * 1024, 32 * 1024**3)

    def _empty_cache():
        reclaimed["called"] = True

    monkeypatch.setattr(torch.cuda, "mem_get_info", _mem_info)
    monkeypatch.setattr(
        torch.cuda,
        "memory_reserved",
        lambda _d: (0 if reclaimed["called"] else 150 * 1024 * 1024),
    )
    monkeypatch.setattr(torch.cuda, "memory_allocated", lambda _d: 0)
    monkeypatch.setattr(torch.cuda, "empty_cache", _empty_cache)

    allocated_shapes = []

    def _fake_empty(shape, dtype=None, device=None):
        allocated_shapes.append(shape)
        return torch.zeros((4, 576), dtype=torch.bfloat16)

    monkeypatch.setattr(torch, "empty", _fake_empty)
    out = attn_mod._alloc_int8_prefill_bf16_scratch(fake_dev, 200000)
    assert reclaimed["called"] is True
    assert allocated_shapes == [(200000, 576)]
    assert out is not None

    # If post-reclaim VRAM is still below headroom + need_bytes, skip cleanly without allocating.
    reclaimed["called"] = False
    allocated_shapes.clear()
    monkeypatch.setattr(
        torch.cuda,
        "mem_get_info",
        lambda _d: (
            (350 if not reclaimed["called"] else 200) * 1024 * 1024,
            32 * 1024**3,
        ),
    )
    monkeypatch.setattr(
        torch.cuda,
        "memory_reserved",
        lambda _d: (150 * 1024 * 1024 if not reclaimed["called"] else 0),
    )
    assert attn_mod._alloc_int8_prefill_bf16_scratch(fake_dev, 200000) is None
    assert reclaimed["called"] is True
    assert allocated_shapes == []


def test_sparse_mla_dummy_run_accounts_for_int8_prefill_scratch_peak(monkeypatch):
    """Metadata-free profiling dummy run temporarily allocates the hard-capped BF16 scratch."""
    from vllm.model_executor.layers.attention.mla_attention import (
        MLACommonMetadataBuilder,
    )

    mla, _ = _make_int8_sparse_mla(monkeypatch, num_heads=16)
    monkeypatch.setattr(
        MLACommonMetadataBuilder,
        "determine_chunked_prefill_workspace_size",
        staticmethod(lambda _vc: 8),
    )
    monkeypatch.setattr(
        attn_mod,
        "get_forward_context",
        lambda: SimpleNamespace(attn_metadata=None),
    )
    monkeypatch.setattr(attn_mod.ixf_ops, "sparse_flash_attn", Mock(), raising=False)
    monkeypatch.setattr(
        attn_mod.ixf_ops, "glm_dsa_dequant_paged_int8", Mock(), raising=False
    )

    real_empty = torch.empty
    seen_allocs: list[tuple[tuple[int, ...], torch.dtype]] = []

    def _tracking_empty(shape, *args, **kwargs):
        dtype = kwargs.get("dtype")
        seen_allocs.append((tuple(shape), dtype))
        return real_empty((1,), dtype=dtype or torch.bfloat16)

    monkeypatch.setattr(torch, "empty", _tracking_empty)

    q = torch.zeros((4, 16, 256), dtype=torch.bfloat16)
    kv_c = torch.zeros((4, 512), dtype=torch.bfloat16)
    k_pe = torch.zeros((4, 64), dtype=torch.bfloat16)
    pos = torch.arange(4, dtype=torch.int64)

    # (a) cap = 16 MiB -> dummy run temporarily allocates ws_buf AND (cap_rows, 576) bf16
    monkeypatch.setattr(
        attn_mod.ilu_envs, "VLLM_ILU_GLM_DSA_INT8_PREFILL_SCRATCH_MB", 16, raising=False
    )
    out = mla.forward(q, kv_c, k_pe, pos)
    assert out.shape == (4, 16 * 256)
    expected_cap_rows = (16 * 1024 * 1024) // (576 * 2)
    assert (expected_cap_rows, 576) in [s for s, _ in seen_allocs]
    assert ((expected_cap_rows, 576), torch.bfloat16) in seen_allocs

    # (b) cap = 0 -> dummy run skips INT8 prefill scratch allocation
    seen_allocs.clear()
    monkeypatch.setattr(
        attn_mod.ilu_envs, "VLLM_ILU_GLM_DSA_INT8_PREFILL_SCRATCH_MB", 0, raising=False
    )
    mla.forward(q, kv_c, k_pe, pos)
    assert all(shape != (expected_cap_rows, 576) for shape, _ in seen_allocs)

    # (c) missing dequant op -> dummy run skips INT8 prefill scratch allocation
    seen_allocs.clear()
    monkeypatch.setattr(
        attn_mod.ilu_envs, "VLLM_ILU_GLM_DSA_INT8_PREFILL_SCRATCH_MB", 16, raising=False
    )
    monkeypatch.setattr(
        attn_mod.ixf_ops, "glm_dsa_dequant_paged_int8", None, raising=False
    )
    mla.forward(q, kv_c, k_pe, pos)
    assert all(shape != (expected_cap_rows, 576) for shape, _ in seen_allocs)

    # (d) CUDA graph capture -> skips dummy-run INT8 prefill scratch allocation
    seen_allocs.clear()
    monkeypatch.setattr(
        attn_mod.ixf_ops, "glm_dsa_dequant_paged_int8", Mock(), raising=False
    )
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: True)
    mla.forward(q, kv_c, k_pe, pos)
    assert all(shape != (expected_cap_rows, 576) for shape, _ in seen_allocs)


# ---------------------------------------------------------------------------
# 4. _sparse_mla_kernel_int8 dispatch (prefill fast, zero-scratch fallback, decode/CG)
# ---------------------------------------------------------------------------


def test_sparse_mla_kernel_int8_prefill_fallback_and_decode_dispatch(monkeypatch):
    cache = attn_mod.GlmDsaTopkConvertCache()
    mla, _ = _make_int8_sparse_mla(monkeypatch, num_heads=32, topk_convert_cache=cache)
    mla.topk_indices_buffer = torch.zeros((64, 8), dtype=torch.int32)

    # Padded BLNHC-like uint8 [B=4, BS=64, 624] with 2496B block stride alignment
    # Block payload is 64*624 = 39936 bytes (already divisible by 2496 = 16*2496),
    # add 4 extra rows of padding to verify flat_kv_row_view -> block_stride_rows=68.
    raw_backing = torch.zeros((4, 68, 624), dtype=torch.uint8)
    kv_cache = raw_backing[:, :64, :]

    # Multi-req block table sharing physical block 1 (dedup: {1, 2, 3} -> 3 blocks)
    md = SimpleNamespace(
        block_size=64,
        block_table=torch.tensor([[1, 2, 0], [1, 3, 0]], dtype=torch.int32),
        seq_lens=torch.tensor([100, 120], dtype=torch.int32),
        req_id_per_token=torch.cat(
            [torch.zeros(32, dtype=torch.int32), torch.ones(32, dtype=torch.int32)]
        ),
    )

    dequant_mock = Mock()
    sfa_mock = Mock(return_value=torch.ones((64, 32, 512), dtype=torch.bfloat16))
    sfa_int8_mock = Mock(
        return_value=torch.full((64, 32, 512), 2.0, dtype=torch.bfloat16)
    )
    diff_kv_mock = Mock(
        return_value=torch.full((4, 32, 512), 3.0, dtype=torch.bfloat16)
    )
    convert_mock = Mock(
        side_effect=lambda req_ids, bt, raw, **kw: (
            torch.zeros((raw.shape[0], raw.shape[1]), dtype=torch.int32),
            torch.full((raw.shape[0],), raw.shape[1], dtype=torch.int32),
        )
    )
    monkeypatch.setattr(
        attn_mod.ixf_ops, "glm_dsa_dequant_paged_int8", dequant_mock, raising=False
    )
    monkeypatch.setattr(attn_mod.ixf_ops, "sparse_flash_attn", sfa_mock, raising=False)
    monkeypatch.setattr(
        attn_mod.ixf_ops, "sparse_flash_attn_int8_kv", sfa_int8_mock, raising=False
    )
    monkeypatch.setattr(
        attn_mod.ixf_ops,
        "dsa_flash_mla_sparse_fwd_diff_kv",
        diff_kv_mock,
        raising=False,
    )
    monkeypatch.setattr(
        attn_mod, "triton_convert_req_index_to_global_index", convert_mock
    )
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
    monkeypatch.setattr(
        attn_mod.ilu_envs,
        "VLLM_ILU_GLM_DSA_INT8_PREFILL_SCRATCH_MB",
        320,
        raising=False,
    )

    q_prefill = torch.randn((64, 32, 576), dtype=torch.bfloat16)

    # (a) Prefill fast path: dedups 4 refs -> 3 unique blocks (192 rows), calls dequant + sfa
    out1 = mla._sparse_mla_kernel_int8(q_prefill, kv_cache, md)
    assert out1.shape == (64, 32, 512)
    assert dequant_mock.call_count == 1
    assert dequant_mock.call_args[0][1].numel() == 3
    assert dequant_mock.call_args[1]["out"].shape == (3 * 64, 1, 576)
    assert sfa_mock.call_count == 1
    assert convert_mock.call_count == 1

    # Shared layer reuses compact dedup & GlmDsaTopkConvertCache int8 prefill entry
    _ = mla._sparse_mla_kernel_int8(q_prefill, kv_cache, md)
    assert dequant_mock.call_count == 2
    assert convert_mock.call_count == 1  # topk conversion reused!

    # Invalidation clears prefill topk cache
    cache.invalidate()
    _ = mla._sparse_mla_kernel_int8(q_prefill, kv_cache, md)
    assert convert_mock.call_count == 2

    # (b) Soft cap = 0 -> seamless fallback to zero-scratch sparse_flash_attn_int8_kv
    # with BLNHC padded block_stride_rows = 68
    monkeypatch.setattr(
        attn_mod.ilu_envs, "VLLM_ILU_GLM_DSA_INT8_PREFILL_SCRATCH_MB", 0, raising=False
    )
    out_fb = mla._sparse_mla_kernel_int8(q_prefill, kv_cache, md)
    assert torch.all(out_fb == 2.0)
    assert sfa_int8_mock.call_count == 1
    assert convert_mock.call_args[1]["BLOCK_STRIDE_ROWS"] == 68

    # (c) Decode (num_tokens < 64) -> dsa_flash_mla_sparse_fwd_diff_kv with block_stride_rows=68
    q_decode = torch.randn((4, 32, 576), dtype=torch.bfloat16)
    out_dec = mla._sparse_mla_kernel_int8(q_decode, kv_cache, md)
    assert torch.all(out_dec == 3.0)
    assert diff_kv_mock.call_count == 1
    assert convert_mock.call_args[1]["BLOCK_STRIDE_ROWS"] == 68

    # (d) CUDA Graph capture with >=64 tokens also bypasses prefill scratch -> diff_kv
    monkeypatch.setattr(
        attn_mod.ilu_envs,
        "VLLM_ILU_GLM_DSA_INT8_PREFILL_SCRATCH_MB",
        320,
        raising=False,
    )
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: True)
    diff_kv_mock.return_value = torch.full((64, 32, 512), 4.0, dtype=torch.bfloat16)
    out_cg = mla._sparse_mla_kernel_int8(q_prefill, kv_cache, md)
    assert torch.all(out_cg == 4.0)
    assert diff_kv_mock.call_count == 2
    assert sfa_mock.call_count == 3  # unchanged during capture

    # (e) Eager decode (num_prefills == 0, num_tokens >= 64, not capturing)
    #     must bypass prefill scratch & sparse_flash_attn_int8_kv -> diff_kv.
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
    md_eager_decode = SimpleNamespace(
        block_size=64,
        num_reqs=64,
        num_prefills=0,
        num_decodes=64,
        block_table=torch.zeros((64, 4), dtype=torch.int32),
        seq_lens=torch.full((64,), 128, dtype=torch.int32),
        req_id_per_token=torch.arange(64, dtype=torch.int32),
    )
    diff_kv_mock.return_value = torch.full((64, 32, 512), 5.0, dtype=torch.bfloat16)
    sfa_before = sfa_mock.call_count
    sfa_int8_before = sfa_int8_mock.call_count
    out_ed = mla._sparse_mla_kernel_int8(q_prefill, kv_cache, md_eager_decode)
    assert torch.all(out_ed == 5.0)
    assert sfa_mock.call_count == sfa_before
    assert sfa_int8_mock.call_count == sfa_int8_before
    assert diff_kv_mock.call_count == 3

    # (f) Compact block dedup respects md.num_reqs and ignores padded tail rows.
    md_padded = SimpleNamespace(
        block_size=64,
        num_reqs=2,
        block_table=torch.tensor(
            [[1, 2, 0], [1, 3, 0], [99, 98, 97], [88, 87, 86]], dtype=torch.int32
        ),
        seq_lens=torch.tensor([100, 120, 192, 192], dtype=torch.int32),
    )
    n_blks, block_ids, compact_bt = attn_mod._get_int8_prefill_compact(
        md_padded, torch.device("cpu")
    )
    assert n_blks == 3
    assert set(block_ids.tolist()) == {1, 2, 3}
    assert compact_bt.shape == (4, 3)
    assert torch.all(compact_bt[2:] == 0)

    # (g) Empty batch returns zero tensor without invoking kernels
    out_zero = mla._sparse_mla_kernel_int8(q_prefill[:0], kv_cache, md)
    assert out_zero.shape == (0, 32, 512)


# ---------------------------------------------------------------------------
# 5. Forward wiring: 1-kernel glm_dsa_prepare_int8 vs split glm_dsa_quant_insert_int8
# ---------------------------------------------------------------------------


def test_sparse_mla_forward_prepare_int8_and_split_fallback(monkeypatch):
    mla, _ = _make_int8_sparse_mla(monkeypatch, num_heads=4, has_prepare_int8=True)
    mla.kv_cache = torch.zeros((2, 64, 624), dtype=torch.uint8)
    mla._k_up_proj = lambda x: torch.zeros((x.shape[0], 4, 512), dtype=torch.bfloat16)
    mla._v_up_proj = lambda x, outputs=None: torch.zeros(
        (x.shape[0], 4, 256), dtype=torch.bfloat16
    )
    mla.rotary_emb = SimpleNamespace(
        is_neox_style=False,
        cos_sin_cache=torch.ones((64, 64), dtype=torch.float32),
        __call__=Mock(side_effect=AssertionError("split rotary must be skipped")),
    )

    prepared_q = torch.randn((3, 4, 576), dtype=torch.bfloat16)
    prepare_mock = Mock(return_value=prepared_q)
    insert_mock = Mock()
    monkeypatch.setattr(
        attn_mod.ixf_ops, "glm_dsa_prepare_int8", prepare_mock, raising=False
    )
    monkeypatch.setattr(
        attn_mod.ixf_ops, "glm_dsa_quant_insert_int8", insert_mock, raising=False
    )
    seen_q = {}

    def _capture_int8_kernel(q_in, kv_in, md_in, **kw):
        seen_q["tensor"] = q_in
        return torch.zeros((q_in.shape[0], 4, 512), dtype=torch.bfloat16)

    mla._sparse_mla_kernel_int8 = _capture_int8_kernel
    md = SimpleNamespace(
        num_actual_tokens=3,
        pcp_world_size=1,
        num_decode_tokens=3,
        slot_mapping=torch.tensor([0, 1, 2], dtype=torch.int32),
        block_size=64,
    )
    monkeypatch.setattr(
        attn_mod,
        "get_forward_context",
        lambda: SimpleNamespace(attn_metadata={mla.prefix: md}),
    )

    q = torch.randn((3, 4, 256), dtype=torch.bfloat16)
    raw_c = torch.randn((3, 512), dtype=torch.bfloat16)
    k_pe = torch.randn((3, 64), dtype=torch.bfloat16)
    pos = torch.arange(3, dtype=torch.int32)
    rms_w = torch.ones(512, dtype=torch.bfloat16)

    out = mla.forward(q, raw_c, k_pe, pos, kv_rms_weight=rms_w, kv_rms_eps=1e-6)
    assert out.shape == (3, 4 * 256)
    assert prepare_mock.call_count == 1
    assert insert_mock.call_count == 0
    assert seen_q["tensor"].data_ptr() == prepared_q.data_ptr()
    assert torch.equal(seen_q["tensor"], prepared_q)

    # When kv_rms_weight is omitted (split path), falls back to glm_dsa_quant_insert_int8
    rotary_calls = []

    class _CallableRotary:
        is_neox_style = False
        cos_sin_cache = torch.ones((64, 64), dtype=torch.float32)

        def __call__(self, p, qp, kp):
            rotary_calls.append(p.shape[0])
            return qp, kp

    mla.rotary_emb = _CallableRotary()
    out2 = mla.forward(q, raw_c, k_pe, pos)
    assert out2.shape == (3, 4 * 256)
    assert rotary_calls == [3]
    assert insert_mock.call_count == 1

    # Non-BF16 kv_rms_weight must disarm 1-kernel prepare fusion and fall back cleanly
    rms_mock = Mock(return_value=raw_c)
    monkeypatch.setattr(attn_mod.ixf_ops, "rms_norm", rms_mock, raising=False)
    out3 = mla.forward(
        q, raw_c, k_pe, pos, kv_rms_weight=rms_w.float(), kv_rms_eps=1e-6
    )
    assert out3.shape == (3, 4 * 256)
    assert prepare_mock.call_count == 1  # not called again
    assert rms_mock.call_count == 1
    assert insert_mock.call_count == 2


def test_mla_attention_wrapper_passes_raw_kv_when_int8_prepare_enabled():
    """Verify IluGlmMoeDsaMLAAttention skips kv_a_layernorm when use_int8_prepare_fusion=True."""
    attn = object.__new__(attn_mod.IluGlmMoeDsaMLAAttention)
    attn.q_lora_rank = 16
    attn.kv_lora_rank = 512
    attn.qk_rope_head_dim = 64
    attn.num_local_heads = 2
    attn.qk_head_dim = 256
    attn.indexer = None
    attn.skip_topk = True
    attn.topk_convert_cache = None

    raw_packed = torch.randn((3, 16 + 512 + 64), dtype=torch.bfloat16)
    attn.fused_qkv_a_proj = lambda _x: (raw_packed, None)
    attn.q_a_layernorm = lambda x: x
    attn.q_b_proj = lambda _x: (
        torch.zeros((3, 2 * 256), dtype=torch.bfloat16),
        None,
    )
    norm_weight = torch.ones(512, dtype=torch.bfloat16)
    attn.kv_a_layernorm = SimpleNamespace(
        weight=norm_weight,
        variance_epsilon=1e-6,
        __call__=Mock(side_effect=AssertionError("kv_a_layernorm must be skipped")),
    )
    captured = {}

    class _FakeInnerMLA:
        use_rms_rope_fp8_kv_fusion = False
        _decode_prepare_enabled = False
        use_int8_prepare_fusion = True

        def __call__(
            self, q, kv_a, k_pe, positions, w=None, eps=None, return_fp8_output=False
        ):
            captured["kv_a"] = kv_a
            captured["w"] = w
            captured["eps"] = eps
            return torch.zeros((3, 2 * 256), dtype=torch.bfloat16)

    attn.mla_attn = _FakeInnerMLA()
    attn.o_proj = lambda x: (x, None)

    out = attn.forward(
        torch.arange(3, dtype=torch.int64),
        torch.zeros((3, 64), dtype=torch.bfloat16),
    )
    assert out.shape == (3, 2 * 256)
    assert torch.equal(captured["kv_a"], raw_packed[:, 16 : 16 + 512])
    assert captured["w"] is norm_weight
    assert captured["eps"] == pytest.approx(1e-6)


# ---------------------------------------------------------------------------
# 6. Mooncake topology namespace isolation across all 4 GLM-5.3 INT8/BF16 combos
# ---------------------------------------------------------------------------


def test_mooncake_namespace_distinct_for_glm53_int8_combinations(
    monkeypatch, ivcore11_arch
):
    def _ns(main_int8: bool, idx_int8: bool) -> str:
        monkeypatch.setattr(
            attn_mod.ilu_envs, "VLLM_ILU_GLM_DSA_INT8_KV", main_int8, raising=False
        )
        if idx_int8:
            monkeypatch.setenv("VLLM_ILU_INDEXER_KV_DTYPE", "int8")
        else:
            monkeypatch.delenv("VLLM_ILU_INDEXER_KV_DTYPE", raising=False)

        vcfg = _make_vllm_config()
        main_spec = (
            MLAAttentionSpec(
                block_size=64,
                num_kv_heads=1,
                head_size=624,
                dtype=torch.uint8,
                cache_dtype_str="int8_glm_dsa",
                block_stride_alignment=2496,
            )
            if main_int8
            else MLAAttentionSpec(
                block_size=64,
                num_kv_heads=1,
                head_size=576,
                dtype=torch.bfloat16,
                cache_dtype_str="auto",
            )
        )
        idx_spec = (
            MLAAttentionSpec(
                block_size=64,
                num_kv_heads=1,
                head_size=132,
                dtype=torch.uint8,
                cache_dtype_str="int8_indexer",
                cache_role=SparseCacheRole.INDEXER,
            )
            if idx_int8
            else MLAAttentionSpec(
                block_size=64,
                num_kv_heads=1,
                head_size=128,
                dtype=torch.bfloat16,
                cache_role=SparseCacheRole.INDEXER,
            )
        )
        uniform = UniformTypeKVCacheSpecs(
            block_size=64,
            kv_cache_specs={
                "model.layers.0.self_attn.attn": main_spec,
                "model.layers.0.self_attn.indexer.k_cache": idx_spec,
            },
        )
        kv_cfg = KVCacheConfig(
            num_blocks=8,
            kv_cache_tensors=[],
            kv_cache_groups=[
                KVCacheGroupSpec(
                    [
                        "model.layers.0.self_attn.attn",
                        "model.layers.0.self_attn.indexer.k_cache",
                    ],
                    uniform,
                )
            ],
        )
        return compute_store_topology_namespace(vcfg, kv_cfg, hash_block_size=64)

    combos = [
        _ns(False, False),
        _ns(True, False),
        _ns(False, True),
        _ns(True, True),
    ]
    assert len(set(combos)) == 4


def test_mooncake_namespace_non_target_model_unaffected_by_glm_int8_env(
    monkeypatch, ivcore11_arch
):
    """Non-target models (e.g. Qwen3 BF16) must keep identical Mooncake namespaces
    when VLLM_ILU_GLM_DSA_INT8_KV is toggled off/on/off (R1/R3)."""
    from vllm.v1.kv_cache_interface import FullAttentionSpec

    monkeypatch.delenv("VLLM_ILU_DS41_COMPRESSED_KV_FORMAT", raising=False)
    monkeypatch.delenv("VLLM_ILU_COMPRESSED_KV_FORMAT", raising=False)
    monkeypatch.delenv("VLLM_ILU_DS41_INDEXER_KV_LAYOUT", raising=False)
    monkeypatch.delenv("VLLM_ILU_INDEXER_KV_DTYPE", raising=False)
    monkeypatch.delenv("VLLM_ILU_V41_INDEXER_KV_DTYPE", raising=False)
    monkeypatch.delenv("VLLM_ILU_DS4_INDEXER_KV_DTYPE", raising=False)
    monkeypatch.delenv("VLLM_PP_LAYER_PARTITION", raising=False)

    qwen_hf = SimpleNamespace(
        model_type="qwen3",
        architectures=["Qwen3ForCausalLM"],
        num_hidden_layers=36,
    )
    qwen_vcfg = SimpleNamespace(
        parallel_config=SimpleNamespace(
            tensor_parallel_size=1,
            pipeline_parallel_size=1,
            prefill_context_parallel_size=1,
            decode_context_parallel_size=1,
        ),
        cache_config=SimpleNamespace(cache_dtype="auto"),
        model_config=SimpleNamespace(
            architectures=["Qwen3ForCausalLM"],
            hf_config=qwen_hf,
            hf_text_config=qwen_hf,
        ),
    )
    bf16_spec = FullAttentionSpec(
        block_size=64,
        num_kv_heads=8,
        head_size=128,
        dtype=torch.bfloat16,
    )
    kv_cfg = KVCacheConfig(
        num_blocks=16,
        kv_cache_tensors=[],
        kv_cache_groups=[
            KVCacheGroupSpec(["model.layers.0.self_attn.attn"], bf16_spec)
        ],
    )

    monkeypatch.setattr(
        attn_mod.ilu_envs, "VLLM_ILU_GLM_DSA_INT8_KV", False, raising=False
    )
    ns_off_1 = compute_store_topology_namespace(qwen_vcfg, kv_cfg, hash_block_size=64)

    monkeypatch.setattr(
        attn_mod.ilu_envs, "VLLM_ILU_GLM_DSA_INT8_KV", True, raising=False
    )
    ns_on = compute_store_topology_namespace(qwen_vcfg, kv_cfg, hash_block_size=64)

    monkeypatch.setattr(
        attn_mod.ilu_envs, "VLLM_ILU_GLM_DSA_INT8_KV", False, raising=False
    )
    ns_off_2 = compute_store_topology_namespace(qwen_vcfg, kv_cfg, hash_block_size=64)

    # Exact digest pinned against main@d53e520c.
    assert ns_off_1 == ns_on == ns_off_2 == "@ilu_mc_v1:e480bd1a08d9b484"


def test_mooncake_namespace_dsv41_compressed_kv_matches_main_baseline(
    monkeypatch, ivcore11_arch
):
    """Existing DeepSeek-V4.1 compressed KV (i4g32 + int8_indexer_split) must
    keep the exact main@d53e520c Mooncake namespace regardless of GLM switches."""
    monkeypatch.delenv("VLLM_ILU_COMPRESSED_KV_FORMAT", raising=False)
    monkeypatch.delenv("VLLM_ILU_INDEXER_KV_DTYPE", raising=False)
    monkeypatch.delenv("VLLM_ILU_V41_INDEXER_KV_DTYPE", raising=False)
    monkeypatch.delenv("VLLM_ILU_DS4_INDEXER_KV_DTYPE", raising=False)
    monkeypatch.setenv("VLLM_ILU_DS41_COMPRESSED_KV_FORMAT", "i4g32")
    monkeypatch.setenv("VLLM_ILU_DS41_INDEXER_KV_LAYOUT", "split")
    monkeypatch.setenv("VLLM_PP_LAYER_PARTITION", "5,5,5,5,5,5,5,5")

    dsv41_hf = SimpleNamespace(
        model_type="deepseek_v41",
        architectures=["DeepseekV41ForCausalLM"],
        num_hidden_layers=40,
    )
    dsv41_vcfg = SimpleNamespace(
        parallel_config=SimpleNamespace(
            tensor_parallel_size=1,
            pipeline_parallel_size=8,
            prefill_context_parallel_size=1,
            decode_context_parallel_size=1,
        ),
        cache_config=SimpleNamespace(cache_dtype="bfloat16"),
        model_config=SimpleNamespace(
            architectures=["DeepseekV41ForCausalLM"],
            hf_config=dsv41_hf,
            hf_text_config=dsv41_hf,
        ),
    )
    main_spec = MLAAttentionSpec(
        block_size=64,
        num_kv_heads=1,
        head_size=288,
        dtype=torch.uint8,
        cache_dtype_str="i4g32",
    )
    idx_spec = MLAAttentionSpec(
        block_size=64,
        num_kv_heads=1,
        head_size=132,
        dtype=torch.uint8,
        cache_dtype_str="int8_indexer_split",
        cache_role=SparseCacheRole.INDEXER,
    )
    dsv41_kv = KVCacheConfig(
        num_blocks=16,
        kv_cache_tensors=[],
        kv_cache_groups=[
            KVCacheGroupSpec(["model.layers.2.self_attn.attn"], main_spec),
            KVCacheGroupSpec(["model.layers.2.self_attn.indexer.k_cache"], idx_spec),
        ],
    )

    monkeypatch.setattr(
        attn_mod.ilu_envs, "VLLM_ILU_GLM_DSA_INT8_KV", False, raising=False
    )
    ns_off = compute_store_topology_namespace(dsv41_vcfg, dsv41_kv, hash_block_size=64)

    monkeypatch.setattr(
        attn_mod.ilu_envs, "VLLM_ILU_GLM_DSA_INT8_KV", True, raising=False
    )
    ns_on = compute_store_topology_namespace(dsv41_vcfg, dsv41_kv, hash_block_size=64)

    # Exact digest pinned against main@d53e520c.
    assert ns_off == ns_on == "@ilu_mc_v1:c444c4fd2296a7b7"


def test_int8_prefill_scratch_early_lower_bound_and_metadata_reuse(
    monkeypatch, ivcore11_arch
):
    """Verify early lower-bound fallback skips compact/unique on fresh metadata,
    does not falsely reject shared prefixes, and caches compact across layers (#108954)."""
    monkeypatch.setenv("VLLM_ILU_GLM_DSA_INT8_PREFILL_SCRATCH_MB", "320")

    unique_calls = [0]
    orig_unique = torch.unique

    def _counting_unique(*args, **kwargs):
        unique_calls[0] += 1
        return orig_unique(*args, **kwargs)

    monkeypatch.setattr(torch, "unique", _counting_unique)

    sfa_calls = [0]
    monkeypatch.setattr(
        attn_mod.ixf_ops,
        "glm_dsa_dequant_paged_int8",
        lambda kv_cache, block_ids, out=None: out.zero_(),
        raising=False,
    )
    monkeypatch.setattr(
        attn_mod.ixf_ops,
        "sparse_flash_attn",
        lambda q, *a, **kw: (
            sfa_calls.__setitem__(0, sfa_calls[0] + 1)
            or torch.zeros((q.shape[0], q.shape[1], 512), dtype=q.dtype)
        ),
        raising=False,
    )
    monkeypatch.setattr(
        attn_mod,
        "triton_convert_req_index_to_global_index",
        lambda *a, **kw: (
            torch.zeros((64, 4), dtype=torch.int32),
            torch.full((64,), 4, dtype=torch.int32),
        ),
    )

    impl = SimpleNamespace(
        num_heads=32,
        kv_lora_rank=512,
        softmax_scale=1.0,
        topk_convert_cache=None,
        topk_indices_buffer=torch.zeros((64, 4), dtype=torch.int32),
    )
    q = torch.zeros((64, 32, 576), dtype=torch.bfloat16)
    kv_cache = torch.zeros((8, 64, 624), dtype=torch.uint8)

    # 1) Fresh metadata with limit=0 returns None immediately (0 unique, no cache built).
    monkeypatch.setenv("VLLM_ILU_GLM_DSA_INT8_PREFILL_SCRATCH_MB", "0")
    md_zero = SimpleNamespace(
        block_size=64,
        num_reqs=2,
        max_seq_len=2560 * 64,
        prefill_max_seq_len=2560 * 64,
        seq_lens=torch.tensor([2560 * 64, 2560 * 64], dtype=torch.int32),
        block_table=torch.zeros((2, 2560), dtype=torch.int32),
        req_id_per_token=torch.zeros(64, dtype=torch.int32),
    )
    assert (
        attn_mod.IluGlmMoeDsaSparseMLA._attend_int8_prefill_sfa(
            impl, q, kv_cache, md_zero
        )
        is None
    )
    assert unique_calls[0] == 0
    assert not hasattr(md_zero, "_ilu_int8_prefill_compact")

    # 2) Fresh metadata where single request alone needs 360 MiB (> 320 MiB):
    #    early lower bound returns None with 0 compact/unique work.
    monkeypatch.setenv("VLLM_ILU_GLM_DSA_INT8_PREFILL_SCRATCH_MB", "320")
    md_single_over = SimpleNamespace(
        block_size=64,
        num_reqs=1,
        max_seq_len=5120 * 64,
        prefill_max_seq_len=5120 * 64,
        seq_lens=torch.tensor([5120 * 64], dtype=torch.int32),
        block_table=torch.arange(5120, dtype=torch.int32).unsqueeze(0),
        req_id_per_token=torch.zeros(64, dtype=torch.int32),
    )
    assert (
        attn_mod.IluGlmMoeDsaSparseMLA._attend_int8_prefill_sfa(
            impl, q, kv_cache, md_single_over
        )
        is None
    )
    assert unique_calls[0] == 0
    assert not hasattr(md_single_over, "_ilu_int8_prefill_compact")

    # 3) Fresh metadata with 2 requests sharing all 2560 blocks (180 MiB <= 320 MiB):
    #    lower bound does NOT falsely reject; 2nd layer reuses compact without re-unique.
    shared_row = torch.arange(2560, dtype=torch.int32)
    md_shared = SimpleNamespace(
        block_size=64,
        num_reqs=2,
        max_seq_len=2560 * 64,
        prefill_max_seq_len=2560 * 64,
        seq_lens=torch.tensor([2560 * 64, 2560 * 64], dtype=torch.int32),
        seq_lens_cpu=torch.tensor([2560 * 64, 2560 * 64], dtype=torch.int32),
        block_table=torch.stack([shared_row, shared_row], dim=0),
        req_id_per_token=torch.zeros(64, dtype=torch.int32),
    )
    monkeypatch.setattr(
        attn_mod,
        "_alloc_int8_prefill_bf16_scratch",
        lambda device, total_rows: torch.zeros(total_rows * 576, dtype=torch.bfloat16)
        if total_rows * 576 * 2 <= 320 * 1024 * 1024
        else None,
    )
    out1 = attn_mod.IluGlmMoeDsaSparseMLA._attend_int8_prefill_sfa(
        impl, q, kv_cache, md_shared
    )
    assert out1 is not None and sfa_calls[0] == 1 and unique_calls[0] == 1
    out2 = attn_mod.IluGlmMoeDsaSparseMLA._attend_int8_prefill_sfa(
        impl, q, kv_cache, md_shared
    )
    assert out2 is not None and sfa_calls[0] == 2 and unique_calls[0] == 1

    # 4) Fresh metadata with 2 disjoint requests (360 MiB > 320 MiB) falls back on
    #    layer 1 and reuses cached compact without repeating unique on layer 2.
    md_disjoint = SimpleNamespace(
        block_size=64,
        num_reqs=2,
        max_seq_len=2560 * 64,
        prefill_max_seq_len=2560 * 64,
        seq_lens=torch.tensor([2560 * 64, 2560 * 64], dtype=torch.int32),
        seq_lens_cpu=torch.tensor([2560 * 64, 2560 * 64], dtype=torch.int32),
        block_table=torch.stack(
            [
                torch.arange(2560, dtype=torch.int32),
                torch.arange(2560, 5120, dtype=torch.int32),
            ],
            dim=0,
        ),
        req_id_per_token=torch.zeros(64, dtype=torch.int32),
    )
    assert (
        attn_mod.IluGlmMoeDsaSparseMLA._attend_int8_prefill_sfa(
            impl, q, kv_cache, md_disjoint
        )
        is None
    )
    assert unique_calls[0] == 2
    assert (
        attn_mod.IluGlmMoeDsaSparseMLA._attend_int8_prefill_sfa(
            impl, q, kv_cache, md_disjoint
        )
        is None
    )
    assert unique_calls[0] == 2
