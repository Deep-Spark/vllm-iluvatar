# SPDX-License-Identifier: Apache-2.0
"""Check default decode dispatch and index representation without a model."""

import weakref
from types import SimpleNamespace

import pytest
import torch


@pytest.fixture(autouse=True)
def _read_test_environment_without_cache(monkeypatch):
    from vllm import envs

    # A prior test may have warmed the service's process-wide env cache.
    reader = envs.__getattr__
    if hasattr(reader, "__wrapped__"):
        monkeypatch.setattr(envs, "__getattr__", reader.__wrapped__)


def _config(cache="bfloat16", **shape):
    text = dict(
        kv_lora_rank=512,
        qk_nope_head_dim=256,
        qk_rope_head_dim=0,
        num_attention_heads=64,
    )
    text.update(shape)
    return SimpleNamespace(
        attention_config=SimpleNamespace(hisparse_config=None),
        cache_config=SimpleNamespace(cache_dtype=cache),
        model_config=SimpleNamespace(
            dtype=torch.bfloat16, hf_text_config=SimpleNamespace(**text)
        ),
        parallel_config=SimpleNamespace(tensor_parallel_size=2),
    )


@pytest.mark.parametrize(
    "enabled,compact,prefills,heads,expected",
    [
        (None, True, 0, 32, "pool4"),
        (False, True, 0, 32, "paged"),
        (True, True, 0, 32, "pool4"),
        (False, True, 1, 32, "pool4"),
        (True, True, 1, 32, "pool4"),
        (True, False, 0, 32, "paged"),
        (True, False, 1, 32, "token"),
        (True, True, 0, 16, "paged"),
        (True, True, 1, 16, "pool4"),
        (True, True, 0, 8, "paged"),
        (True, True, 1, 8, "token"),
    ],
)
def test_pool4_decode_dispatch(
    monkeypatch, enabled, compact, prefills, heads, expected
):
    from vllm_iluvatar.envs import _ILU_CANONICAL_ONLY_ENV_VARS
    from vllm_iluvatar.v1.attention.backends.mla import ilu_flashmla_sparse as mod

    if enabled is None:
        key = "VLLM_ILU_GLM5NEXT_MLA_POOL4_DECODE"
        monkeypatch.delenv(key, raising=False)
        enabled = _ILU_CANONICAL_ONLY_ENV_VARS[key]()
    impl = mod.IluFlashMLASparseImpl.__new__(mod.IluFlashMLASparseImpl)
    impl.use_ixattn_kpool4 = False
    impl._indexer = SimpleNamespace(compact_pool_indices=compact)
    impl.use_pool4_decode = enabled
    impl.softmax_scale = 0.0625
    q = torch.zeros(3, heads, 512, dtype=torch.bfloat16)
    kv = torch.zeros(128, 1, 512, dtype=torch.bfloat16)
    selection = torch.zeros(3, 512 if compact else 2048, dtype=torch.int32)
    lengths = torch.tensor([1, 2, 3], dtype=torch.int32)
    metadata = SimpleNamespace(
        num_prefills=prefills,
        num_decodes=1,
        topk_tokens=2048,
        req_id_per_token=None,
        block_table=None,
        seq_lens=None,
        query_start_loc=None,
        block_size=128,
    )
    calls = []

    def global_pool_indices(*args, expand):
        calls.append(("expand", expand))
        return torch.zeros(3, 2176 if expand else 576, dtype=torch.int32), lengths

    def paged(query, cache, indices, valid_lengths, scale):
        calls.append(("paged", indices.shape[-1]))
        assert valid_lengths is lengths
        return torch.zeros_like(query)

    def sparse(query, cache, indices, valid_lengths, kpool):
        calls.append(("sparse", kpool))
        assert valid_lengths is lengths
        return torch.zeros_like(query)

    monkeypatch.setattr(mod, "global_pool_indices", global_pool_indices)
    monkeypatch.setattr(
        mod.ixf_ops,
        "global_topk_indices_and_lens",
        lambda *args: (torch.zeros(3, 2176, dtype=torch.int32), lengths),
    )
    monkeypatch.setattr(mod.ixfops, "flash_mla_sparse_with_kvcache", paged)
    monkeypatch.setattr(impl, "_bf16_flash_mla_kernel", sparse)
    result = impl._forward_bf16_kv(q, kv, selection, metadata)
    assert result.shape == q.shape
    if compact:
        assert calls[0] == ("expand", expected != "pool4")
    assert calls[-1] == (
        ("paged", 2176)
        if expected == "paged"
        else ("sparse", 4 if expected == "pool4" else 1)
    )


def test_pool4_decode_default_and_override(monkeypatch):
    from vllm_iluvatar.envs import _ILU_CANONICAL_ONLY_ENV_VARS

    key = "VLLM_ILU_GLM5NEXT_MLA_POOL4_DECODE"
    monkeypatch.delenv(key, raising=False)
    assert _ILU_CANONICAL_ONLY_ENV_VARS[key]() is True
    monkeypatch.setenv(key, "0")
    assert _ILU_CANONICAL_ONLY_ENV_VARS[key]() is False
    monkeypatch.setenv(key, "1")
    assert _ILU_CANONICAL_ONLY_ENV_VARS[key]() is True


@pytest.mark.parametrize(
    "arch,cache,kpool,width",
    [
        ("ivcore11", "bfloat16", 4, 512),
        ("ivcore11", "auto", 4, 512),
        ("ivcore11", "fp8", 4, 2176),
        ("ivcore30", "bfloat16", 4, 512),
        ("ivcore11", "bfloat16", 1, 2048),
    ],
)
def test_logical_topk_width_and_mtp_row_compaction(
    monkeypatch, arch, cache, kpool, width
):
    from vllm.models.glm5next.common.mtp import Glm5NextMultiTokenPredictor

    from vllm_iluvatar.models.glm5next.attention import glm5next_topk_buffer_width

    monkeypatch.setattr(torch, "corex_arch", arch, raising=False)
    monkeypatch.setattr(
        "ixformer.inference.ixattn_backend.ixattn_available", lambda: True
    )
    monkeypatch.setenv("VLLM_ILU_MLA_ATTN_QUANT_TYPE", "BF16")
    cfg = _config(cache)
    assert glm5next_topk_buffer_width(cfg, 2048, kpool) == width
    indices = torch.arange(6 * width, dtype=torch.int32).view(6, width)
    selected = torch.tensor([5, 0, 3])
    expected = indices[selected].clone()
    model = SimpleNamespace(
        _mtp_mla_attns=[SimpleNamespace(topk_indices_buffer=indices)]
    )
    Glm5NextMultiTokenPredictor.compact_topk_indices(model, selected)
    torch.testing.assert_close(indices[:3], expected)


@pytest.mark.parametrize(
    "cache_bytes,prefills,decodes,heads,explicit_backend,expected_kpool,expected_backend",
    [
        ((1 << 31) + 1024, 1, 0, 64, None, 4, None),
        ((1 << 31) + 1024, 1, 1, 64, None, 4, None),
        (4096, 0, 1, 64, None, 4, None),
        (4096, 1, 0, 64, "ixinfer", 4, "ixinfer"),
        (4096, 1, 0, 8, None, 1, None),
    ],
)
def test_compact_kpool4_dispatch_without_env(
    monkeypatch,
    cache_bytes,
    prefills,
    decodes,
    heads,
    explicit_backend,
    expected_kpool,
    expected_backend,
):
    from vllm_iluvatar.v1.attention.backends.mla import ilu_flashmla_sparse as mod

    impl = mod.IluFlashMLASparseImpl.__new__(mod.IluFlashMLASparseImpl)
    impl._indexer = SimpleNamespace(compact_pool_indices=True)
    impl.use_ixattn_kpool4 = False
    impl.use_pool4_decode = True
    impl.softmax_scale = 0.0625
    impl.num_heads = heads
    q = torch.empty(512, heads, 512, dtype=torch.bfloat16, device="meta")
    kv = torch.empty(cache_bytes // 1024, 1, 512, dtype=torch.bfloat16, device="meta")
    selection = torch.empty(512, 512, dtype=torch.int32, device="meta")
    lengths = torch.empty(512, dtype=torch.int32, device="meta")
    metadata = SimpleNamespace(
        num_prefills=prefills,
        num_decodes=decodes,
        topk_tokens=2048,
        req_id_per_token=None,
        block_table=None,
        seq_lens=None,
        query_start_loc=None,
        block_size=128,
    )
    calls = []

    def producer(*args, expand):
        calls.append(("expand", expand))
        return selection, lengths

    def sparse_fwd(**kwargs):
        calls.append(("fwd", kwargs["kpool"], kwargs.get("backend")))
        assert kwargs["topk_length"] is lengths
        return torch.empty_like(q)

    monkeypatch.setattr(mod, "global_pool_indices", producer)
    monkeypatch.setattr(mod.ixfops, "flash_mla_sparse_fwd", sparse_fwd)
    out = impl._forward_bf16_kv(q, kv, selection, metadata, backend=explicit_backend)
    assert out.shape == q.shape
    assert calls[0] == ("expand", expected_kpool != 4)
    assert calls[-1] == ("fwd", expected_kpool, expected_backend)


@pytest.mark.parametrize("ixattn,int8", [(False, False), (True, True)])
def test_cq_compact_pool_gate_preserves_other_backends(monkeypatch, ixattn, int8):
    from vllm_iluvatar.models.glm5next.attention import glm5next_topk_buffer_width

    monkeypatch.setattr(torch, "corex_arch", "ivcore30", raising=False)
    monkeypatch.setattr(
        "ixformer.inference.ixattn_backend.ixattn_available", lambda: ixattn
    )
    monkeypatch.setenv("VLLM_ILU_MLA_ATTN_QUANT_TYPE", "INT8" if int8 else "BF16")
    cfg = _config()
    assert glm5next_topk_buffer_width(cfg, 2048, 4) == 2176


@pytest.mark.parametrize(
    "shape",
    [
        {"qk_rope_head_dim": 64},
        {"kv_lora_rank": 256},
        {"qk_nope_head_dim": 128},
        {"num_attention_heads": 16},
        {"num_attention_heads": 65},
    ],
)
def test_cq_compact_pool_requires_supported_attention(monkeypatch, shape):
    from vllm_iluvatar.models.glm5next.attention import glm5next_topk_buffer_width

    monkeypatch.setattr(torch, "corex_arch", "ivcore30", raising=False)
    monkeypatch.setattr(
        "ixformer.inference.ixattn_backend.ixattn_available", lambda: True
    )
    monkeypatch.setenv("VLLM_ILU_MLA_ATTN_QUANT_TYPE", "BF16")
    assert glm5next_topk_buffer_width(_config(**shape), 2048, 4) == 2176


def test_mtp_reuses_physical_rows_and_frozen_tail(monkeypatch):
    from ixformer.inference.functions import (
        ref_gather_kpool4_rows,
        ref_pool_indices_to_ixattn_kpool4,
    )

    from vllm_iluvatar.models.glm5next.mtp import IluGlm5NextMultiTokenPredictor
    from vllm_iluvatar.v1.attention.backends.mla import ilu_flashmla_sparse as mod

    impl = mod.IluFlashMLASparseImpl.__new__(mod.IluFlashMLASparseImpl)
    impl.use_ixattn_kpool4 = impl.use_ixattn_compact_pools = True
    impl._reuse_ixattn_pool_indices = False
    impl._ixattn_pool_starts = torch.empty((6, 1, 64), dtype=torch.int32)
    impl._ixattn_token_counts = torch.empty(6, dtype=torch.int32)
    impl._ixattn_decode_plans = [(0, 1)] * 7
    impl._ixattn_decode_workspace = None
    impl.softmax_scale = 1 / 16
    assert impl.configure_mtp_pool_reuse(3)
    indices = torch.arange(4, dtype=torch.int32).repeat(6, 1)
    positions = torch.tensor([8, 9, 10, 11, 12, 13])
    metadata = SimpleNamespace(
        req_id_per_token=torch.zeros(6, dtype=torch.int32),
        block_table=torch.tensor([[2]], dtype=torch.int32),
        block_size=128,
        slot_mapping=torch.arange(6),
    )
    q = torch.zeros(6, 16, 512, dtype=torch.bfloat16)
    kv = torch.zeros(384, 1, 512, dtype=torch.bfloat16)
    calls = []
    observed = []

    def mapping(*args, **kwargs):
        calls.append("map")
        ref_pool_indices_to_ixattn_kpool4(*args, **kwargs)

    def attention(**kwargs):
        observed.append((kwargs["indices"].clone(), kwargs["topk_length"].clone()))
        return torch.zeros_like(kwargs["q"])

    monkeypatch.setattr(mod.ixfops, "pool_indices_to_ixattn_kpool4", mapping)
    monkeypatch.setattr(mod.ixfops, "gather_kpool4_rows", ref_gather_kpool4_rows)
    monkeypatch.setattr(mod.ixfops, "flash_mla_sparse_fwd", attention)
    model = IluGlm5NextMultiTokenPredictor.__new__(IluGlm5NextMultiTokenPredictor)
    torch.nn.Module.__init__(model)
    model._mtp_mla_attns = [
        SimpleNamespace(skip_topk=False, topk_indices_buffer=indices)
    ]
    model._mtp_pool_impls = [impl]
    model.set_skip_topk(False)
    impl._forward_bf16_kv(q, kv, indices, metadata, positions=positions)
    row_ids = torch.tensor([4, 0, 2])
    expected = tuple(t[row_ids].clone() for t in observed[-1])
    model.compact_topk_indices(row_ids)
    model.set_skip_topk(True)
    # Change all inputs that a remapping would read, including crossing a pool
    # boundary. The frozen selection must survive all four draft iterations.
    positions.add_(7)
    indices.fill_(777)
    metadata.block_table.fill_(0)
    impl._ixattn_pool_starts.fill_(-99)
    for _ in range(4):
        impl._forward_bf16_kv(q[:3], kv, indices[:3], metadata, positions=positions[:3])
        for got, want in zip(observed[-1], expected):
            torch.testing.assert_close(got, want, atol=0, rtol=0)
    assert calls == ["map"]
    model.set_skip_topk(False)
    indices.copy_(torch.arange(4, dtype=torch.int32))
    impl._forward_bf16_kv(q, kv, indices, metadata, positions=positions)
    assert calls == ["map", "map"]
    model.compact_topk_indices(row_ids[:1])
    assert torch.all(impl._ixattn_reuse_starts[1:] == -1)
    assert torch.all(impl._ixattn_reuse_counts[1:] == 0)


def test_mtp_legacy_logical_compaction_is_unchanged():
    from vllm_iluvatar.models.glm5next.mtp import IluGlm5NextMultiTokenPredictor

    model = IluGlm5NextMultiTokenPredictor.__new__(IluGlm5NextMultiTokenPredictor)
    torch.nn.Module.__init__(model)
    indices = torch.arange(6 * 512, dtype=torch.int32).view(6, 512)
    rows = torch.tensor([5, 0, 3])
    expected = indices[rows].clone()
    model._mtp_mla_attns = [
        SimpleNamespace(skip_topk=False, topk_indices_buffer=indices)
    ]
    model._mtp_pool_impls = [None]
    model.set_skip_topk(True)
    model.compact_topk_indices(rows)
    assert model._mtp_mla_attns[0].skip_topk
    torch.testing.assert_close(indices[:3], expected, atol=0, rtol=0)


def test_glm5next_fp8_attn_config_and_compact_pools(monkeypatch):
    from vllm_iluvatar.models.glm5next import attention as attn_mod

    monkeypatch.setattr(attn_mod, "is_ivcore30", lambda: True)
    monkeypatch.delenv("VLLM_ILU_GLM5_FP8_ATTN", raising=False)

    from ixformer.inference import ixattn_backend

    monkeypatch.setattr(torch, "corex_arch", "ivcore30", raising=False)
    monkeypatch.setattr(ixattn_backend, "ixattn_available", lambda: True)
    cfg_bf16 = _config("auto")
    cfg_bf16.model_config.architectures = ["Glm5NextForConditionalGeneration"]
    cfg_bf16.model_config.hf_text_config.index_kpool = 4
    assert attn_mod.glm5next_fp8_attn_enabled_for_config(cfg_bf16) is False
    assert attn_mod.glm5next_topk_buffer_width(cfg_bf16, 2048, 4) == 512

    # Enabled via VLLM_ILU_GLM5_FP8_ATTN=1 -> compact 512-pool topk buffer.
    monkeypatch.setenv("VLLM_ILU_GLM5_FP8_ATTN", "1")
    assert attn_mod.glm5next_fp8_attn_enabled_for_config(cfg_bf16) is True
    assert attn_mod.glm5next_uses_compact_pool_indices(cfg_bf16, 4) is True
    assert attn_mod.glm5next_topk_buffer_width(cfg_bf16, 2048, 4) == 512

    # TP=8 -> 64 // 8 == 8 local heads (unsupported by ixattn) -> clean BF16 fallback!
    cfg_tp8 = _config("auto", index_kpool=4)
    cfg_tp8.model_config.architectures = ["Glm5NextForConditionalGeneration"]
    cfg_tp8.parallel_config.tensor_parallel_size = 8
    assert attn_mod.glm5next_fp8_attn_enabled_for_config(cfg_tp8) is False
    assert attn_mod.glm5next_topk_buffer_width(cfg_tp8, 2048, 4) == 2176

    # Draft TP=8 also falls back cleanly to BF16 MLA.
    cfg_draft_tp8 = SimpleNamespace(
        cache_config=SimpleNamespace(cache_dtype="auto"),
        model_config=cfg_bf16.model_config,
        parallel_config=SimpleNamespace(tensor_parallel_size=2),
        speculative_config=SimpleNamespace(draft_tensor_parallel_size=8),
    )
    assert attn_mod.glm5next_fp8_attn_enabled_for_config(cfg_draft_tp8) is False

    # Also enabled via --kv-cache-dtype fp8 when env var is unset.
    monkeypatch.delenv("VLLM_ILU_GLM5_FP8_ATTN", raising=False)
    cfg_fp8_cli = SimpleNamespace(
        attention_config=cfg_bf16.attention_config,
        cache_config=SimpleNamespace(cache_dtype="auto", _ilu_glm5next_fp8_kv=True),
        model_config=cfg_bf16.model_config,
        parallel_config=cfg_bf16.parallel_config,
    )
    assert attn_mod.glm5next_fp8_attn_enabled_for_config(cfg_fp8_cli) is True
    assert attn_mod.glm5next_topk_buffer_width(cfg_fp8_cli, 2048, 4) == 512

    cfg_pd = _config("auto", index_kpool=4)
    cfg_pd.model_config.architectures = ["Glm5NextForConditionalGeneration"]
    cfg_pd.kv_transfer_config = SimpleNamespace(kv_role="kv_producer")
    monkeypatch.setenv("VLLM_ILU_GLM5_FP8_ATTN", "1")
    assert attn_mod._glm5next_fp8_mla_unmet_reason(cfg_pd) == (
        "PD currently requires BF16 GLM5Next MLA"
    )
    assert attn_mod.glm5next_fp8_attn_enabled_for_config(cfg_pd) is False


def test_ixattn_pool4_query_row_limit():
    from vllm_iluvatar.models.glm5next.attention import (
        _fp8_mla_forward_mqa,
        _fp8_mla_scratch,
    )
    from vllm_iluvatar.v1.attention.backends.mla.ilu_flashmla_sparse import (
        IluFlashMLASparseImpl,
        validate_ixattn_pool4_query_rows,
    )

    validate_ixattn_pool4_query_rows(65535, name="max_num_batched_tokens")
    with pytest.raises(ValueError, match=r"max_num_batched_tokens <= 65535, got 65536"):
        _fp8_mla_scratch(torch.device("cpu"), 65536, 64, 512)

    q = SimpleNamespace(shape=(65536, 64, 512))
    with pytest.raises(ValueError, match=r"Q rows per step <= 65535, got 65536"):
        _fp8_mla_forward_mqa(None, q, None, None, None)
    impl = SimpleNamespace(use_ixattn_kpool4=True)
    with pytest.raises(ValueError, match=r"Q rows per step <= 65535, got 65536"):
        IluFlashMLASparseImpl._forward_bf16_kv(impl, q, None, None, None)


@pytest.fixture
def isolated_workspace(monkeypatch):
    from vllm.v1.worker import workspace

    monkeypatch.setattr(workspace, "_manager", None)
    return workspace


def test_glm5next_fp8_mla_scratch_releases_with_worker(isolated_workspace):
    from vllm_iluvatar.models.glm5next.attention import _fp8_mla_scratch

    device = torch.device("cpu")
    isolated_workspace.init_workspace_manager(device)
    first_layer = _fp8_mla_scratch(device, 8192, 64, 512)
    assert _fp8_mla_scratch(device, 8192, 64, 512) is first_layer
    assert first_layer["q_fp8"].shape == (8192, 64, 512)
    assert first_layer["q_scale"].shape == (8192, 64)
    old_tensors = [weakref.ref(tensor) for tensor in first_layer.values()]
    del first_layer
    assert all(ref() is not None for ref in old_tensors)

    isolated_workspace.reset_workspace_manager()
    isolated_workspace.init_workspace_manager(device)
    second_layer = _fp8_mla_scratch(device, 2048, 64, 512)
    assert second_layer["q_fp8"].shape == (2048, 64, 512)
    assert second_layer["q_scale"].shape == (2048, 64)
    assert all(ref() is None for ref in old_tensors)


@pytest.mark.skipif(
    not torch.cuda.is_available() or getattr(torch, "corex_arch", None) != "ivcore30",
    reason="ixattn GLM-5.3 FP8 sparse MLA requires ivcore30 GPU",
)
@pytest.mark.parametrize("num_tokens", [1, 4, 21])
@pytest.mark.parametrize("num_heads", [32, 64])
def test_glm5next_fp8_mla_e2e_layer_vs_bf16_and_cudagraph(
    num_tokens, num_heads, isolated_workspace
):
    from vllm_iluvatar.models.glm5next.attention import install_glm5next_fp8_mla
    from vllm_iluvatar.v1.attention.backends.mla.ilu_flashmla_sparse import (
        IluFlashMLASparseImpl,
    )

    torch.manual_seed(42 + num_tokens + num_heads)
    device = torch.device("cuda")
    isolated_workspace.init_workspace_manager(device)
    kv_lora_rank, qk_nope_dim, v_head_dim = 512, 256, 256
    block_size, num_blocks = 4608, 2

    # Build shared random projections and initial cache history.
    w_uk_t = (
        torch.randn(
            (num_heads, qk_nope_dim, kv_lora_rank), device=device, dtype=torch.bfloat16
        )
        * 0.06
    )
    w_uv = (
        torch.randn(
            (num_heads, kv_lora_rank, v_head_dim), device=device, dtype=torch.bfloat16
        )
        * 0.06
    )

    def make_layer(max_tokens=64):
        topk_buf = torch.full((max_tokens, 512), -1, dtype=torch.int32, device=device)
        indexer = SimpleNamespace(
            compact_pool_indices=True, topk_indices_buffer=topk_buf
        )
        impl = IluFlashMLASparseImpl.__new__(IluFlashMLASparseImpl)
        impl.num_heads = num_heads
        impl.head_size = kv_lora_rank
        impl.kv_cache_dtype = "bfloat16"
        impl.scale = 0.0625
        impl.softmax_scale = 0.0625
        impl.kv_lora_rank = kv_lora_rank
        impl.qk_nope_head_dim = qk_nope_dim
        impl.qk_rope_head_dim = 0
        impl.qk_head_dim = qk_nope_dim
        impl.v_head_dim = v_head_dim
        impl.init_topk_indices_buffer(indexer, topk_buf)
        impl.use_int8_mla = False
        impl.use_pool4_decode = True
        impl.use_ixattn_kpool4 = impl.use_ixattn_compact_pools = True
        impl._reuse_ixattn_pool_indices = False
        # 512 selected pools plus a possibly partial tail, padded for ixattn.
        impl._ixattn_pool_starts = torch.empty(
            (max_tokens, 1, 576), dtype=torch.int32, device=device
        )
        impl._ixattn_token_counts = torch.empty(
            max_tokens, dtype=torch.int32, device=device
        )
        impl._ixattn_decode_plans = [(0, 0)] * (max_tokens + 1)
        impl._ixattn_decode_workspace = None
        impl.dcp_world_size = 1
        impl.W_UK_T = w_uk_t
        impl.W_UV = w_uv
        layer = SimpleNamespace(
            head_size=kv_lora_rank,
            kv_lora_rank=kv_lora_rank,
            indexer=indexer,
            non_causal_multi_token_decode=False,
            rotary_emb=None,
            _k_scale=torch.ones((), dtype=torch.float32, device=device),
            impl=impl,
        )
        return layer, impl, topk_buf

    bf16_layer, bf16_impl, bf16_topk = make_layer()
    fp8_layer, fp8_impl, fp8_topk = make_layer()
    vllm_cfg = SimpleNamespace(
        device_config=SimpleNamespace(device_type="cuda"),
        scheduler_config=SimpleNamespace(max_num_batched_tokens=64),
        cache_config=SimpleNamespace(block_size=block_size),
    )
    install_glm5next_fp8_mla(fp8_layer, vllm_cfg)
    spec = fp8_layer.get_kv_cache_spec(vllm_cfg)
    assert spec.dtype == torch.float8_e4m3fn
    assert spec.page_size_bytes == block_size * 512

    hist_bf16 = (
        torch.randn(
            (num_blocks, block_size, kv_lora_rank), device=device, dtype=torch.bfloat16
        )
        * 0.5
    )
    hist_fp8 = hist_bf16.to(torch.float8_e4m3fn)
    # Re-align bf16 history to quantized bytes plus fresh write test on tail slots.
    q = (
        torch.randn(
            (num_tokens, num_heads, qk_nope_dim), device=device, dtype=torch.bfloat16
        )
        * 0.3
    )
    k_c = (
        torch.randn((num_tokens, kv_lora_rank), device=device, dtype=torch.bfloat16)
        * 0.5
    )
    k_pe = torch.empty((num_tokens, 0), device=device, dtype=torch.bfloat16)
    start_pos = block_size - 2
    positions = torch.arange(
        start_pos, start_pos + num_tokens, device=device, dtype=torch.int64
    )

    # Straddle the 4608-token block boundary across physical blocks [1, 0].
    block_table = torch.tensor([[1, 0]], dtype=torch.int32, device=device)
    slots = torch.tensor(
        [
            int(block_table[0, (start_pos + i) // block_size].item()) * block_size
            + (start_pos + i) % block_size
            for i in range(num_tokens)
        ],
        dtype=torch.int64,
        device=device,
    )
    pool_sel = torch.randint(
        0, start_pos // 4, (num_tokens, 512), dtype=torch.int32, device=device
    )
    bf16_topk[:num_tokens].copy_(pool_sel)
    fp8_topk[:num_tokens].copy_(pool_sel)

    meta = SimpleNamespace(
        num_actual_tokens=num_tokens,
        num_prefills=1 if num_tokens > 4 else 0,
        num_decodes=0 if num_tokens > 4 else 1,
        topk_tokens=2048,
        slot_mapping=slots,
        req_id_per_token=torch.zeros((num_tokens,), dtype=torch.int32, device=device),
        block_table=block_table,
        seq_lens=torch.tensor(
            [start_pos + num_tokens], dtype=torch.int32, device=device
        ),
        query_start_loc=torch.tensor([0, num_tokens], dtype=torch.int32, device=device),
        block_size=block_size,
    )

    out_bf16 = torch.empty(
        (num_tokens, num_heads * v_head_dim), device=device, dtype=torch.bfloat16
    )
    out_fp8 = torch.empty_like(out_bf16)
    bf16_impl.forward_full(
        bf16_layer, q, k_c, k_pe, hist_bf16, meta, out_bf16, positions
    )
    fp8_impl.forward_full(fp8_layer, q, k_c, k_pe, hist_fp8, meta, out_fp8, positions)

    cos = torch.nn.functional.cosine_similarity(
        out_fp8.float().flatten(), out_bf16.float().flatten(), dim=0
    ).item()
    assert cos > 0.998, f"FP8 forward_full vs BF16 cosine similarity too low: {cos}"

    # Verify CUDA Graph capture & replay on decode/MTP shapes.
    if num_tokens <= 4:
        g = torch.cuda.CUDAGraph()
        side = torch.cuda.Stream()
        side.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(side):
            for _ in range(2):
                fp8_impl.forward_full(
                    fp8_layer, q, k_c, k_pe, hist_fp8, meta, out_fp8, positions
                )
        torch.cuda.current_stream().wait_stream(side)
        with torch.cuda.graph(g):
            fp8_impl.forward_full(
                fp8_layer, q, k_c, k_pe, hist_fp8, meta, out_fp8, positions
            )
        q.normal_(0, 0.25)
        k_c.normal_(0, 0.4)
        out_graph = out_fp8.clone()
        g.replay()
        out_graph.copy_(out_fp8)
        out_eager = torch.empty_like(out_fp8)
        fp8_impl.forward_full(
            fp8_layer, q, k_c, k_pe, hist_fp8, meta, out_eager, positions
        )
        torch.testing.assert_close(out_graph, out_eager, rtol=0, atol=0)


def test_hisparse_pool4_uses_token_indices(monkeypatch):
    from vllm_iluvatar.models.glm5next import attention as attn_mod

    monkeypatch.setattr(torch, "corex_arch", "ivcore11", raising=False)
    config = _config()
    assert attn_mod.glm5next_topk_buffer_width(config, 2048, 4) == 512
    config.attention_config.hisparse_config = object()
    assert attn_mod.glm5next_topk_buffer_width(config, 2048, 4) == 2176


def test_glm5next_hisparse_mixed_batch_reads_matching_kv_and_indices(monkeypatch):
    from vllm.v1.attention.backends.mla.index_group import HiSparseMLAIndexGroup

    from vllm_iluvatar.v1.attention.backends.mla import hisparse_helper
    from vllm_iluvatar.v1.attention.backends.mla.ilu_flashmla_sparse import (
        IluFlashMLASparseImpl,
    )

    group = object.__new__(HiSparseMLAIndexGroup)
    logical = torch.tensor([[10], [20], [30]])
    hot = torch.tensor([3, 4])
    staged = torch.tensor([5, 6])
    resident = object()
    host = object()
    monkeypatch.setattr(group, "cache", lambda _: resident)

    def decode(g, i, topk, md):
        assert g is group and i == 0
        torch.testing.assert_close(topk, logical[:1])
        return hot, torch.tensor([1]), torch.tensor([1])

    def prefill(g, i, topk, md, *, host_kv, layer_cache, num_decode_tokens):
        assert host_kv is host and layer_cache is resident and num_decode_tokens == 1
        torch.testing.assert_close(topk, logical[1:])
        return staged, torch.tensor([1, 0]), torch.tensor([1, 1])

    monkeypatch.setattr(hisparse_helper, "hisparse_decode_kv_and_topk", decode)
    monkeypatch.setattr(hisparse_helper, "hisparse_prefill_kv_and_topk", prefill)
    impl = IluFlashMLASparseImpl.__new__(IluFlashMLASparseImpl)
    impl.index_group = group
    impl.index_group_index = 0
    impl.topk_indices_buffer = logical
    monkeypatch.setattr(
        impl, "_bf16_flash_mla_kernel", lambda q, kv, idx, lens, *, backend: q + kv[idx]
    )
    result = impl._forward_hisparse_bf16(
        torch.tensor([0, 10, 20]),
        host,
        SimpleNamespace(num_decode_tokens=1),
        None,
    )
    torch.testing.assert_close(result, torch.tensor([4, 16, 25]))


@pytest.mark.parametrize(
    "arch,enabled,pool,expected",
    [
        ("Glm5NextForConditionalGeneration", True, 4, True),
        ("Glm5NextForConditionalGeneration", False, 4, False),
        ("Glm5NextForConditionalGeneration", True, 1, False),
        ("HYV4ForCausalLM", True, 4, False),
    ],
)
def test_pooled_hisparse_layout_scope(arch, enabled, pool, expected):
    from vllm.v1.kv_cache_interface import MLAAttentionSpec, SparseCacheRole

    from vllm_iluvatar.ilu_patch.general_patches.models.glm5next.patch_hisparse_pooled_indexer import (
        _uses_pooled_layout,
    )

    config = _config()
    config.model_config.architectures = [arch]
    config.attention_config.hisparse_config = {} if enabled else None
    spec = MLAAttentionSpec(
        block_size=64,
        num_kv_heads=1,
        head_size=128,
        dtype=torch.bfloat16,
        cache_role=SparseCacheRole.INDEXER,
        tokens_per_state=pool,
    )
    assert _uses_pooled_layout(config, {"indexer": spec}) is expected


@pytest.mark.parametrize("enabled_first", [True, False])
def test_pool4_hisparse_backend_isolation(enabled_first):
    from vllm.v1.kv_cache_interface import KVCacheLayout
    from vllm.v1.worker.utils import select_common_block_size

    from vllm_iluvatar.models.glm5next.attention import (
        IluGlm5NextIndexerBackend,
        IluGlm5NextIndexerCache,
        IluGlm5NextTailCache,
        configure_pooled_mla,
        glm5next_index_group_builder,
    )
    from vllm_iluvatar.models.glm5next.hisparse import (
        Glm5NextHiSparseMLABackend,
    )
    from vllm_iluvatar.v1.attention.backends.mla.ilu_flashmla_sparse import (
        IluFlashMLASparseBackend,
    )
    from vllm_iluvatar.v1.attention.backends.mla.ilu_indexer import (
        IluDeepseekV32IndexerBackend,
        IluKpoolTailBackend,
    )

    for enabled in (enabled_first, not enabled_first):
        cfg = _config(index_kpool=4)
        cfg.attention_config.hisparse_config = {} if enabled else None
        layer = SimpleNamespace(attn_backend=IluFlashMLASparseBackend)
        cache = SimpleNamespace(_hisparse=enabled)
        configure_pooled_mla(layer, cfg, 1)
        assert layer.attn_backend is IluFlashMLASparseBackend
        configure_pooled_mla(layer, cfg, 4)
        if not enabled:
            assert layer.attn_backend is IluFlashMLASparseBackend
            assert glm5next_index_group_builder(cfg, torch.zeros(1)) is None
        idx = IluGlm5NextIndexerCache.get_attn_backend(cache)
        tail = IluGlm5NextTailCache.get_attn_backend(cache)
        assert select_common_block_size(256, [layer.attn_backend, idx, tail]) == (
            128 if enabled else 64
        )
        if enabled:
            assert layer.attn_backend is Glm5NextHiSparseMLABackend
            assert KVCacheLayout.BLHNC in tail.supported_kv_cache_layouts()
        else:
            assert idx is IluGlm5NextIndexerBackend
            assert issubclass(idx, IluDeepseekV32IndexerBackend)
            assert tail is IluKpoolTailBackend
            assert tail.supported_kv_cache_layouts() == (KVCacheLayout.LBHNC,)
        assert IluFlashMLASparseBackend.get_supported_kernel_block_sizes() == [64]
        assert IluDeepseekV32IndexerBackend.get_supported_kernel_block_sizes() == [64]


def test_hisparse_resolver_preserves_pooled_storage_page():
    from vllm.v1.kv_cache_interface import (
        HiSparseHotSpec,
        HiSparseResidentSpec,
        MLAAttentionSpec,
        SparseCacheRole,
    )

    from vllm_iluvatar.models.glm5next.attention import configure_pooled_mla
    from vllm_iluvatar.models.glm5next.hisparse import resolve_pooled_specs
    from vllm_iluvatar.v1.attention.backends.mla.ilu_flashmla_sparse import (
        IluFlashMLASparseBackend,
    )

    cfg = _config(index_kpool=4)
    cfg.attention_config.hisparse_config = SimpleNamespace(
        device_buffer_size=None, eager_host_mirror=True
    )
    cfg.model_config.hf_config = SimpleNamespace(index_topk=2048)
    layer = SimpleNamespace(attn_backend=IluFlashMLASparseBackend)
    configure_pooled_mla(layer, cfg, 4)
    layer.get_attn_backend = lambda: layer.attn_backend
    specs = {
        "mla": MLAAttentionSpec(
            block_size=256,
            num_kv_heads=1,
            head_size=512,
            dtype=torch.bfloat16,
            cache_role=SparseCacheRole.SPARSE,
            is_index_group_leader=True,
        ),
        "idx": MLAAttentionSpec(
            block_size=256,
            num_kv_heads=1,
            head_size=128,
            dtype=torch.bfloat16,
            cache_role=SparseCacheRole.INDEXER,
            tokens_per_state=4,
            storage_block_size=256,
        ),
    }
    resolved = resolve_pooled_specs(cfg, specs, {"mla": layer})
    assert specs["mla"].block_size == 256
    assert resolved["mla"].block_size == 128
    assert resolved["idx"].block_size == 256
    for kind in (HiSparseResidentSpec, HiSparseHotSpec):
        assert [s.block_size for s in resolved.values() if isinstance(s, kind)] == [128]
