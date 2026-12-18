# SPDX-License-Identifier: Apache-2.0
"""Unit tests for GLM-5.4 decode optimizations, env registry, VRAM guard, and dual-pool ixattn."""

from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch
from conftest import requires_cuda

from tests.conftest import requires_corex30
from vllm_iluvatar import envs as ilu_envs
from vllm_iluvatar.models.glm_loop import attention as glm_attn
from vllm_iluvatar.models.glm_loop.model import _has_per_channel_fp8_weight


def test_glm54_env_knobs_registered_and_default_on(monkeypatch):
    expected_true = (
        "VLLM_ILU_SKIP_FP8_INDEXER_EXTERIOR_FILL",
        "VLLM_ILU_FUSED_ROUTER_GATE_TOPK",
        "VLLM_ILU_GLM_DECODE_MOE_MODE1",
        "VLLM_ILU_MOE_PACKED_DEFER_SHARED_JOIN",
        "VLLM_ILU_MOE_FUSED_UNPACK_INDEX_EXPAND",
        "VLLM_ILU_GLM_LOOP_FUSED_SWA",
        "VLLM_ILU_FUSE_INDEXER_WK_WP",
        "VLLM_ILU_GLM_LOOP_1K_PREPARE",
        "VLLM_ILU_GLM_DSA_FUSED_KV_UP",
        "VLLM_ILU_GLM_FUSED_MLP_SWIGLU_FP8",
        "VLLM_ILU_GLM_FUSED_INPUT_LN_FP8",
        "VLLM_ILU_GLM_FUSED_POST_LN_PACK",
    )
    for key in expected_true:
        monkeypatch.delenv(key, raising=False)
        assert key in ilu_envs._ILU_CANONICAL_ONLY_ENV_VARS
        assert getattr(ilu_envs, key) is True
        monkeypatch.setenv(key, "0")
        assert getattr(ilu_envs, key) is False

    monkeypatch.delenv("VLLM_ILU_IXATTN_MAX_Q_CHUNK", raising=False)
    assert ilu_envs.VLLM_ILU_IXATTN_MAX_Q_CHUNK == 4096
    monkeypatch.setenv("VLLM_ILU_IXATTN_MAX_Q_CHUNK", "2048")
    assert ilu_envs.VLLM_ILU_IXATTN_MAX_Q_CHUNK == 2048


def test_ensure_driver_free_vram_policy(monkeypatch):
    calls = []
    monkeypatch.setattr(torch.cuda, "empty_cache", lambda: calls.append(1))
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
    monkeypatch.setattr(
        torch.cuda, "mem_get_info", lambda dev: (100 * 1024 * 1024, 1 << 34)
    )
    monkeypatch.setattr(torch.cuda, "memory_reserved", lambda dev: 1024 * 1024 * 1024)
    monkeypatch.setattr(torch.cuda, "memory_allocated", lambda dev: 256 * 1024 * 1024)

    glm_attn.ensure_driver_free_vram(torch.device("cuda:0"), 512 * 1024 * 1024)
    assert len(calls) == 1

    # Skip during CUDA graph capture.
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: True)
    glm_attn.ensure_driver_free_vram(torch.device("cuda:0"), 512 * 1024 * 1024)
    assert len(calls) == 1

    # Skip when driver free VRAM is ample.
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda dev: (2 << 30, 1 << 34))
    glm_attn.ensure_driver_free_vram(torch.device("cuda:0"), 512 * 1024 * 1024)
    assert len(calls) == 1


def test_can_use_fused_dual_ixattn_toggle_and_contract(monkeypatch):
    class _FakeCudaTensor(torch.Tensor):
        @property
        def is_cuda(self) -> bool:
            return True

    q = torch.zeros((4, 16, 576), dtype=torch.bfloat16).as_subclass(_FakeCudaTensor)
    kv_a = torch.zeros((8, 576), dtype=torch.bfloat16).as_subclass(_FakeCudaTensor)
    kv_b = torch.zeros((8, 576), dtype=torch.bfloat16).as_subclass(_FakeCudaTensor)

    monkeypatch.setattr(glm_attn, "_ixattn_sparse_available", lambda: True)
    monkeypatch.setattr(glm_attn, "_ixattn_extra_pool_supported", lambda: True)
    monkeypatch.setenv("VLLM_ILU_GLM_LOOP_FUSED_SWA", "1")
    assert glm_attn._can_use_fused_dual_ixattn(q, kv_a, kv_b, 1.0 / 16.0) is True
    # Wrong softmax scale rejected on ixattn (fixed 1/16)
    assert glm_attn._can_use_fused_dual_ixattn(q, kv_a, kv_b, 1.0 / 8.0) is False
    # Native ivcore11 path accepts arbitrary scale and head counts (e.g. TP16 h_q=4)
    monkeypatch.setattr(glm_attn, "_ixattn_sparse_available", lambda: False)
    q4 = torch.zeros((4, 4, 576), dtype=torch.bfloat16).as_subclass(_FakeCudaTensor)
    assert glm_attn._can_use_fused_dual_ixattn(q4, kv_a, kv_b, 1.0 / 8.0) is True
    # Disabled via env rejected on both backends
    monkeypatch.setenv("VLLM_ILU_GLM_LOOP_FUSED_SWA", "0")
    assert glm_attn._can_use_fused_dual_ixattn(q, kv_a, kv_b, 1.0 / 16.0) is False


def test_attend_ixattn_dual_delegates_to_ixformer_with_chunking(monkeypatch):
    import ixformer.inference.functions as ixf_ops

    class _FakeCudaTensor(torch.Tensor):
        @property
        def is_cuda(self) -> bool:
            return True

        @classmethod
        def __torch_function__(cls, func, types, args=(), kwargs=None):
            return super().__torch_function__(func, types, args, kwargs or {})

    calls = []

    def fake_fwd(q, kv, indices, scale, **kw):
        calls.append(
            (
                kw.get("backend"),
                tuple(q.shape),
                tuple(kv.shape),
                tuple(indices.shape),
                tuple(kw["extra_kv"].shape),
                tuple(kw["extra_indices"].shape),
                kw["extra_topk_length"].tolist()
                if kw["extra_topk_length"] is not None
                else None,
            )
        )
        out = kw["output"]
        out.fill_(1.5)
        if kw["return_lse"]:
            return out, torch.zeros((q.shape[1], q.shape[0]), dtype=torch.float32)
        return out

    monkeypatch.setattr(glm_attn, "_ixattn_sparse_available", lambda: True)
    monkeypatch.setattr(ixf_ops, "flash_mla_sparse_fwd", fake_fwd)
    monkeypatch.setenv("VLLM_ILU_IXATTN_MAX_Q_CHUNK", "2")

    q = torch.zeros((5, 16, 576), dtype=torch.bfloat16).as_subclass(_FakeCudaTensor)
    kv_a = torch.zeros((10, 576), dtype=torch.bfloat16)
    kv_b = torch.zeros((6, 576), dtype=torch.bfloat16)
    idx_a = torch.zeros((5, 64), dtype=torch.int32)
    idx_b = torch.zeros((5, 64), dtype=torch.int32)
    len_a = torch.full((5,), 10, dtype=torch.int32)
    len_b = torch.arange(1, 6, dtype=torch.int32)

    out, lse = glm_attn._attend_ixattn_dual(
        q, kv_a, idx_a, len_a, kv_b, idx_b, len_b, 1.0 / 16.0, return_lse=True
    )
    assert out.shape == (5, 16, 512)
    assert lse.shape == (16, 5)
    assert all(c[0] == "ixattn" for c in calls)
    assert [c[1][0] for c in calls] == [2, 2, 1]
    assert [c[6] for c in calls] == [[1, 2], [3, 4], [5]]


def test_has_per_channel_fp8_weight(monkeypatch):
    from vllm_iluvatar.model_executor.kernels.linear.scaled_mm.ilu_fp8_block_scaled_mm import (
        IluFp8BlockScaledMMKernel,
    )

    # Real Fp8LinearMethod stores the IluFp8BlockScaledMMKernel instance directly on
    # ``quant_method.fp8_linear`` (no nested ``.kernel`` attribute).
    valid_qm = SimpleNamespace(
        block_quant=True,
        int8_scheme=None,
        fp8_linear=object.__new__(IluFp8BlockScaledMMKernel),
    )
    proj_1d = SimpleNamespace(
        quant_method=valid_qm,
        weight=torch.zeros((64, 128), dtype=torch.float8_e4m3fn),
        weight_scale_inv=torch.ones((64,), dtype=torch.float32),
    )
    proj_2d = SimpleNamespace(
        quant_method=valid_qm,
        weight=torch.zeros((128, 128), dtype=torch.float8_e4m3fn),
        weight_scale_inv=torch.ones((1, 1), dtype=torch.float32),
    )
    proj_no_qm = SimpleNamespace(
        weight=torch.zeros((64, 128), dtype=torch.float8_e4m3fn),
        weight_scale_inv=torch.ones((64,), dtype=torch.float32),
    )
    proj_int8_scheme = SimpleNamespace(
        quant_method=SimpleNamespace(block_quant=False, int8_scheme=object()),
        weight=torch.zeros((64, 128), dtype=torch.float8_e4m3fn),
        weight_scale_inv=torch.ones((64,), dtype=torch.float32),
    )
    monkeypatch.setenv("VLLM_ILU_FP8_BLOCK_SCALED_NATIVE", "0")
    assert _has_per_channel_fp8_weight(proj_1d) is True
    assert _has_per_channel_fp8_weight(proj_2d) is False
    assert _has_per_channel_fp8_weight(proj_no_qm) is False
    assert _has_per_channel_fp8_weight(proj_int8_scheme) is False
    proj_non_parallel = SimpleNamespace(
        input_is_parallel=False,
        quant_method=valid_qm,
        weight=torch.zeros((64, 128), dtype=torch.float8_e4m3fn),
        weight_scale_inv=torch.ones((64,), dtype=torch.float32),
    )
    assert _has_per_channel_fp8_weight(proj_non_parallel) is False
    monkeypatch.setenv("VLLM_ILU_FP8_BLOCK_SCALED_NATIVE", "1")
    assert _has_per_channel_fp8_weight(proj_1d) is False


def test_dequantize_kv_b_block_fp8_non_multiple_of_128_and_e8m0():
    # n=192 with block_size=(128, 128): rows 0..127 use scale[0], rows 128..191 use scale[1].
    w = torch.ones((192, 256), dtype=torch.float8_e4m3fn)
    s = torch.tensor([[2.0, 4.0], [8.0, 16.0]], dtype=torch.float32)
    dq = glm_attn._dequantize_kv_b_block_fp8(w, s, block_size=(128, 128))
    assert torch.equal(dq[:128, :128], torch.full((128, 128), 2.0))
    assert torch.equal(dq[:128, 128:], torch.full((128, 128), 4.0))
    assert torch.equal(dq[128:, :128], torch.full((64, 128), 8.0))
    assert torch.equal(dq[128:, 128:], torch.full((64, 128), 16.0))

    # E8M0 scale decode parity (exponents 128 -> 2.0, 129 -> 4.0, 130 -> 8.0, 131 -> 16.0)
    s_e8m0 = torch.tensor([[128, 129], [130, 131]], dtype=torch.uint8).view(
        torch.float8_e8m0fnu
    )
    dq_e8m0 = glm_attn._dequantize_kv_b_block_fp8(w, s_e8m0, block_size=(128, 128))
    assert torch.equal(dq_e8m0, dq)


def test_prepare_absorbed_weights_supports_int8_and_rejects_int32_kv_b_proj():
    attn = object.__new__(glm_attn.GlmLoopAttention)
    torch.nn.Module.__init__(attn)
    attn.heads = 2
    attn.nope = 128
    attn.value = 128
    attn.kv_rank = 512
    attn.indexer = None
    # INT8 kv_b_proj with weight_scale is supported (ivcore11 w8a8_int8)
    int8_proj = torch.nn.Module()
    int8_proj.weight = torch.nn.Parameter(
        torch.ones((512, 512), dtype=torch.int8), requires_grad=False
    )
    int8_proj.weight_scale = torch.ones((512,), dtype=torch.float32)
    attn.kv_b_proj = int8_proj
    attn.prepare_absorbed_weights()
    assert hasattr(int8_proj, "W_UK_T") and hasattr(int8_proj, "W_UV")
    # Unsupported non-floating-point dtypes (e.g. int32) must still raise NotImplementedError
    int32_proj = torch.nn.Module()
    int32_proj.register_buffer("weight", torch.zeros((512, 512), dtype=torch.int32))
    attn.kv_b_proj = int32_proj
    with pytest.raises(NotImplementedError, match="non-floating-point"):
        attn.prepare_absorbed_weights()


def test_glm_loop_config_strict_validator_rejects_invalid():
    from huggingface_hub.errors import StrictDataclassClassValidationError

    from vllm_iluvatar.models.glm_loop.config import GlmLoopConfig

    GlmLoopConfig()
    with pytest.raises(StrictDataclassClassValidationError, match="loop_swa_window"):
        GlmLoopConfig(text_config={"loop_swa_window": 0})


def test_mtp_load_weights_preserves_separate_embed_tokens_regardless_of_shard_order(
    monkeypatch,
):
    from vllm_iluvatar.models.glm_loop import mtp as glm_mtp

    seen = {}

    def fake_load_decoder_weights(module, weights, num_experts):
        for name, tensor in weights:
            seen[name] = tensor
        return set(seen)

    monkeypatch.setattr(glm_mtp, "load_decoder_weights", fake_load_decoder_weights)
    m = object.__new__(glm_mtp.GlmLoopMTPModel)
    m.model = SimpleNamespace(layers={"78": object()})
    m.config = SimpleNamespace(n_routed_experts=16)

    sep_emb = torch.full((4, 8), 9.0)
    base_emb = torch.full((4, 8), 1.0)
    # Even when base model.embed_tokens.weight arrives AFTER separate MTP embed_tokens,
    # separate MTP embed_tokens must NOT be overwritten.
    m.load_weights(
        [
            ("model.layers.78.embed_tokens.weight", sep_emb),
            ("model.embed_tokens.weight", base_emb),
        ]
    )
    assert seen["model.embed_tokens.weight"] is sep_emb

    seen.clear()
    # When no separate MTP embed_tokens exists, falls back to base model.embed_tokens.weight.
    m.load_weights([("model.embed_tokens.weight", base_emb)])
    assert seen["model.embed_tokens.weight"] is base_emb


def test_glm_loop_text_config_rejects_explicit_invalid_layer_types():
    from vllm_iluvatar.models.glm_loop.config import GlmLoopTextConfig

    with pytest.raises(Exception, match="indexed attention"):
        GlmLoopTextConfig(
            num_hidden_layers=4,
            first_k_dense_replace=1,
            loop_prelude_layers=1,
            loop_layers=2,
            loop_cycles=2,
            loop_coda_layers=1,
            layer_types=["full_attention"] * 4,
        )


def test_indexer_partial_reload_avoids_double_swap_and_clears_caches():
    from vllm_iluvatar.models.glm_loop.model import load_decoder_weights

    class _FakeIndexer(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.wq_b = torch.nn.Linear(4, 4, bias=False)
            self.wq_b.weight_scale_inv = torch.nn.Parameter(
                torch.ones(4), requires_grad=False
            )
            self.wk = torch.nn.Linear(4, 4, bias=False)
            self.k_norm = torch.nn.LayerNorm(4)
            self.weights_proj = torch.nn.Linear(4, 2, bias=False)
            self._swapped_params = {
                "wq_b.weight",
                "wq_b.weight_scale_inv",
                "wk.weight",
                "k_norm.weight",
                "k_norm.bias",
            }
            self._indexer_weights_prepared = True
            self._k_norm_w_fp32 = torch.ones(4)
            self._k_norm_b_fp32 = torch.zeros(4)
            self._k_norm_w_bf16 = torch.ones(4, dtype=torch.bfloat16)
            self._k_norm_b_bf16 = torch.zeros(4, dtype=torch.bfloat16)
            self._wk_wp_weight = torch.ones((6, 4), dtype=torch.bfloat16)

        _tail_rope_swapped = glm_attn.GlmLoopIndexer._tail_rope_swapped
        invalidate_weight_caches = glm_attn.GlmLoopIndexer.invalidate_weight_caches

    class _FakeModel(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.other = torch.nn.Parameter(torch.zeros(4))
            self.idx = _FakeIndexer()

    m = _FakeModel()
    # Reloading unrelated weight must not reset indexer swap flags or caches.
    load_decoder_weights(m, [("other", torch.ones(4))], num_experts=1)
    assert m.idx._tail_rope_swapped is True
    assert m.idx._indexer_weights_prepared is True
    assert m.idx._wk_wp_weight is not None

    # Reloading only weights_proj clears _wk_wp_weight without unswapping wq_b/wk/k_norm.
    load_decoder_weights(
        m, [("idx.weights_proj.weight", torch.zeros((2, 4)))], num_experts=1
    )
    assert m.idx._tail_rope_swapped is True
    assert m.idx._wk_wp_weight is None
    assert m.idx._indexer_weights_prepared is False

    # Reloading ONLY k_norm.weight must discard only k_norm.weight (keeping k_norm.bias).
    load_decoder_weights(m, [("idx.k_norm.weight", torch.ones(4))], num_experts=1)
    assert "k_norm.weight" not in m.idx._swapped_params
    assert "k_norm.bias" in m.idx._swapped_params
    assert "wq_b.weight" in m.idx._swapped_params
    assert "wq_b.weight_scale_inv" in m.idx._swapped_params
    assert "wk.weight" in m.idx._swapped_params
    assert m.idx._tail_rope_swapped is False
    assert m.idx._k_norm_w_fp32 is None
    assert m.idx._k_norm_w_bf16 is None

    # Reloading ONLY wq_b.weight keeps wq_b.weight_scale_inv marked swapped.
    load_decoder_weights(m, [("idx.wq_b.weight", torch.zeros((4, 4)))], num_experts=1)
    assert "wq_b.weight" not in m.idx._swapped_params
    assert "wq_b.weight_scale_inv" in m.idx._swapped_params


@requires_corex30
def test_indexer_prepare_weights_partial_reload_no_double_swap_gpu():
    from vllm_iluvatar.models.glm_loop.model import load_decoder_weights

    class _CudaIndexer(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.width = 128
            self.rope_dim = 64
            self.heads = 2
            self.use_fp8_indexer = True
            self.wq_b = torch.nn.Linear(
                64, 256, bias=False, device="cuda", dtype=torch.bfloat16
            )
            self.wq_b.weight_scale_inv = torch.nn.Parameter(
                torch.arange(256, device="cuda", dtype=torch.float32),
                requires_grad=False,
            )
            self.wk = torch.nn.Linear(
                64, 128, bias=False, device="cuda", dtype=torch.bfloat16
            )
            self.k_norm = torch.nn.LayerNorm(128, device="cuda", dtype=torch.float32)
            self.weights_proj = torch.nn.Linear(
                64, 2, bias=False, device="cuda", dtype=torch.bfloat16
            )
            self._swapped_params: set[str] = set()
            self._indexer_weights_prepared = False
            self._k_norm_w_fp32 = None
            self._k_norm_b_fp32 = None
            self._k_norm_w_bf16 = None
            self._k_norm_b_bf16 = None
            self._wk_wp_weight = None

        _tail_rope_swapped = glm_attn.GlmLoopIndexer._tail_rope_swapped
        invalidate_weight_caches = glm_attn.GlmLoopIndexer.invalidate_weight_caches
        prepare_indexer_weights = glm_attn.GlmLoopIndexer.prepare_indexer_weights

    class _Model(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.idx = _CudaIndexer()

    m = _Model()
    raw_128 = torch.arange(128, device="cuda", dtype=torch.float32)
    swapped_128 = torch.cat([raw_128[64:], raw_128[:64]])
    raw_wq_s = torch.arange(256, device="cuda", dtype=torch.float32)
    swapped_wq_s = torch.cat(
        [raw_wq_s[64:128], raw_wq_s[0:64], raw_wq_s[192:256], raw_wq_s[128:192]]
    )
    with torch.no_grad():
        m.idx.k_norm.weight.copy_(raw_128)
        m.idx.k_norm.bias.copy_(raw_128 + 1000.0)
        m.idx.wq_b.weight.copy_(
            torch.arange(256, device="cuda", dtype=torch.bfloat16)
            .unsqueeze(1)
            .expand(256, 64)
        )
        m.idx.wk.weight.copy_(
            torch.arange(128, device="cuda", dtype=torch.bfloat16)
            .unsqueeze(1)
            .expand(128, 64)
        )

    m.idx.prepare_indexer_weights()
    assert m.idx._tail_rope_swapped is True
    assert torch.equal(m.idx.k_norm.weight, swapped_128)
    assert torch.equal(m.idx.k_norm.bias, swapped_128 + 1000.0)
    assert torch.equal(m.idx.wq_b.weight_scale_inv, swapped_wq_s)

    # Partial reload of ONLY k_norm.weight -> re-prepare swaps k_norm.weight once,
    # and MUST NOT double-swap k_norm.bias back to raw!
    new_kw = raw_128 + 2000.0
    load_decoder_weights(m, [("idx.k_norm.weight", new_kw)], num_experts=1)
    m.idx.prepare_indexer_weights()
    assert torch.equal(m.idx.k_norm.weight, swapped_128 + 2000.0)
    assert torch.equal(m.idx.k_norm.bias, swapped_128 + 1000.0)

    # Partial reload of ONLY wq_b.weight -> re-prepare swaps wq_b.weight once,
    # and MUST NOT double-swap wq_b.weight_scale_inv back to raw!
    new_wq_w = (
        (torch.arange(256, device="cuda", dtype=torch.bfloat16) + 10.0)
        .unsqueeze(1)
        .expand(256, 64)
    )
    load_decoder_weights(m, [("idx.wq_b.weight", new_wq_w)], num_experts=1)
    m.idx.prepare_indexer_weights()
    assert torch.equal(m.idx.wq_b.weight[:, 0], swapped_wq_s.to(torch.bfloat16) + 10.0)
    assert torch.equal(m.idx.wq_b.weight_scale_inv, swapped_wq_s)


def test_ixattn_extra_pool_supported_inspects_public_ixf_ops(monkeypatch):
    import ixformer.inference.functions as ixf_ops
    from ixformer.inference import ixattn_backend

    def _public_with_extra(q, kv, indices, scale, *, extra_kv=None):
        return q

    def _public_without_extra(q, kv, indices, scale):
        return q

    monkeypatch.setattr(
        ixattn_backend,
        "ixattn_sparse_extra_pool_available",
        lambda: True,
        raising=False,
    )
    monkeypatch.setattr(ixf_ops, "flash_mla_sparse_fwd", _public_with_extra)
    monkeypatch.setattr(glm_attn, "_IXATTN_EXTRA_POOL_OK", None)
    assert glm_attn._ixattn_extra_pool_supported() is True

    monkeypatch.setattr(ixf_ops, "flash_mla_sparse_fwd", _public_without_extra)
    monkeypatch.setattr(glm_attn, "_IXATTN_EXTRA_POOL_OK", None)
    assert glm_attn._ixattn_extra_pool_supported() is False


def test_glm54_looped_pp16_pd_semantic_pairing_and_mtp_disambiguation():
    """Verify GLM-5.4 Looped-PP16 <-> Decode+MTP pairing and MTP identity disambiguation."""
    from types import SimpleNamespace

    from vllm_iluvatar.distributed.kv_transfer.kv_connector.v1.ilu_nixl_common.semantic_pairing import (
        select_pp_regions_and_pairings,
        target_pp_ranks,
        transfer_identity,
    )
    from vllm_iluvatar.distributed.kv_transfer.kv_connector.v1.ilu_nixl_push.metadata import (
        IluNixlPushTransferRegion,
    )
    from vllm_iluvatar.models.glm_loop.layout import GlmLoopLayout
    from vllm_iluvatar.models.glm_loop.pp_plan import (
        build_glm_loop_pp_plan,
        format_glm_loop_pp_split,
    )

    assert (
        transfer_identity("language_model.model.layers.78.self_attn.attn")
        == "78:main_mla"
    )
    assert (
        transfer_identity("model.layers.78.mtp_block.self_attn.attn")
        == "78:mtp_main_mla"
    )
    assert (
        transfer_identity("model.layers.78.mtp_block.self_attn.indexer.k_cache")
        == "78:mtp_indexer_k_cache"
    )

    # GLM-5.4 geometry: 78 physical layers (26 prelude + 28 loop x 2 cycles + 24 coda = 106 virtual)
    indexer_types = ["full" if (i % 5 == 0) else "shared" for i in range(106)]
    cfg = SimpleNamespace(
        loop_prelude_layers=26,
        loop_layers=28,
        loop_cycles=2,
        loop_coda_layers=24,
        indexer_types=indexer_types,
    )
    layout = GlmLoopLayout.from_config(cfg)
    anchors = layout.index_anchors(indexer_types)
    n_slots = len(anchors)
    assert n_slots == 106

    p_split = format_glm_loop_pp_split(layout, 16, None)
    d_split = format_glm_loop_pp_split(layout, 1, None)

    def _mk(rid: int, blen: int, name: str, gid: int, layer: int):
        ident = transfer_identity(name)
        kind = ident.split(":", 1)[1]
        return IluNixlPushTransferRegion(
            region_id=rid,
            block_len=blen,
            shared_by=1,
            identities=[ident],
            group_ids=[gid],
            layer_indices=[layer],
            cache_kinds=[kind],
            num_blocks=16,
        )

    d_layer_rids, d_regions, d_g0, d_g1 = {}, [], [], []
    rid = 0
    for s in range(n_slots):
        n = f"language_model.model.layers.{s}.self_attn.attn"
        d_layer_rids[n] = [rid]
        d_regions.append(_mk(rid, 73728, n, 0, s))
        d_g0.append(rid)
        rid += 1
        if s == anchors[s]:
            ni = f"language_model.model.layers.{s}.self_attn.indexer.k_cache"
            d_layer_rids[ni] = [rid]
            d_regions.append(_mk(rid, 16384, ni, 1, s))
            d_g1.append(rid)
            rid += 1
    for n, blen, gid in [
        ("model.layers.78.mtp_block.self_attn.attn", 73728, 0),
        ("model.layers.78.mtp_block.self_attn.indexer.k_cache", 16384, 1),
    ]:
        d_layer_rids[n] = [rid]
        d_regions.append(_mk(rid, blen, n, gid, 78))
        (d_g0 if gid == 0 else d_g1).append(rid)
        rid += 1

    for p_has_mtp in (False, True):
        covered = set()
        for rank in range(16):
            plan = build_glm_loop_pp_plan(layout, indexer_types, rank, 16)
            p_layer_rids, p_regions, p_g0, p_g1 = {}, [], [], []
            prid = 0
            for s in plan.owned_slots:
                n = f"language_model.model.layers.{s}.self_attn.attn"
                p_layer_rids[n] = [prid]
                p_regions.append(_mk(prid, 73728, n, 0, s))
                p_g0.append(prid)
                prid += 1
                if s == anchors[s]:
                    ni = f"language_model.model.layers.{s}.self_attn.indexer.k_cache"
                    p_layer_rids[ni] = [prid]
                    p_regions.append(_mk(prid, 16384, ni, 1, s))
                    p_g1.append(prid)
                    prid += 1
            if p_has_mtp and rank == 15:
                for n, blen, gid in [
                    ("model.layers.78.mtp_block.self_attn.attn", 73728, 0),
                    ("model.layers.78.mtp_block.self_attn.indexer.k_cache", 16384, 1),
                ]:
                    p_layer_rids[n] = [prid]
                    p_regions.append(_mk(prid, blen, n, gid, 78))
                    (p_g0 if gid == 0 else p_g1).append(prid)
                    prid += 1
            assert target_pp_ranks(p_split, rank, d_split, p_layer_rids) == [0]
            _, _, _, _, pairings_pd, inactive = select_pp_regions_and_pairings(
                local_pp_split=p_split,
                local_pp_rank=rank,
                local_layer_region_ids=p_layer_rids,
                local_region_ids_by_group=[p_g0, p_g1],
                remote_pp_split=d_split,
                remote_pp_rank=0,
                remote_layer_region_ids=d_layer_rids,
                remote_region_ids_by_group=[d_g0, d_g1],
                is_hma_required=True,
                local_transfer_regions=p_regions,
                remote_transfer_regions=d_regions,
                include_final_stage_extra_layers=p_has_mtp,
            )
            assert not inactive and len(pairings_pd) == len(p_regions)
            _, _, _, _, pairings_dp, inactive_dp = select_pp_regions_and_pairings(
                local_pp_split=d_split,
                local_pp_rank=0,
                local_layer_region_ids=d_layer_rids,
                local_region_ids_by_group=[d_g0, d_g1],
                remote_pp_split=p_split,
                remote_pp_rank=rank,
                remote_layer_region_ids=p_layer_rids,
                remote_region_ids_by_group=[p_g0, p_g1],
                is_hma_required=True,
                local_transfer_regions=d_regions,
                remote_transfer_regions=p_regions,
                include_final_stage_extra_layers=True,
            )
            assert not inactive_dp and len(pairings_dp) == len(p_regions)
            for pair in pairings_pd:
                covered.add(pair.identity)
        expected_main = {f"{s}:main_mla" for s in range(n_slots)}
        expected_idx = {
            f"{s}:indexer_k_cache" for s in range(n_slots) if s == anchors[s]
        }
        expected_mtp = (
            {"78:mtp_main_mla", "78:mtp_indexer_k_cache"} if p_has_mtp else set()
        )
        assert covered == (expected_main | expected_idx | expected_mtp)


def test_decode_union_group_size_env_gating(monkeypatch) -> None:
    """Verify VLLM_ILU_GLM_LOOP_UNION_G4 default=off and auto/on thresholds."""
    from types import SimpleNamespace

    from vllm_iluvatar import envs as ilu_envs
    from vllm_iluvatar.models.glm_loop import attention as glm_attn

    attn = object.__new__(glm_attn.GlmLoopSparseMLA)
    attn._mtp_num_spec = 3

    def _query(mode: str, num_reqs: int, *, num_prefills: int = 0) -> int:
        monkeypatch.setattr(ilu_envs, "VLLM_ILU_GLM_LOOP_UNION_G4", mode)
        tokens = num_reqs * 4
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

    # Default off prevents high-divergence hash collision latency cliffs.
    assert ilu_envs.VLLM_ILU_GLM_LOOP_UNION_G4 == "off"
    for r in (1, 2, 3, 4, 5):
        assert _query("off", r) == 1
    assert [_query("auto", r) for r in (1, 2, 3, 4, 5)] == [1, 1, 4, 4, 4]
    assert [_query("on", r) for r in (1, 2, 3, 4)] == [1, 4, 4, 4]
    assert _query("on", 4, num_prefills=1) == 1


def test_glm_loop_mlp_accepts_prequantized_int8_tuple() -> None:
    """GlmLoopMLP forwards prequantized (q, scale, dtype) tuples without CPU crash."""
    from unittest.mock import MagicMock

    from vllm_iluvatar.models.glm_loop import attention as glm_attn
    from vllm_iluvatar.models.glm_loop import model as glm_model

    mlp = object.__new__(glm_model.GlmLoopMLP)
    torch.nn.Module.__init__(mlp)
    gate_up = MagicMock()
    down = MagicMock()
    x_q = torch.randint(-8, 8, (4, 16), dtype=torch.int8)
    x_s = torch.ones((4, 1), dtype=torch.float32)
    tup = (x_q, x_s, torch.bfloat16)

    gate_up.return_value = (torch.ones((4, 16), dtype=torch.bfloat16), None)
    down.return_value = (torch.full((4, 16), 2.0, dtype=torch.bfloat16), None)
    down.weight = torch.ones((16, 8), dtype=torch.bfloat16)
    down.bias = None
    mlp.gate_up_proj = gate_up
    mlp.down_proj = down
    mlp._act_fn = lambda t: t[:, :8]

    assert glm_attn.unquantized_linear(gate_up, tup).shape == (4, 16)
    out = mlp.forward(tup)
    assert out.shape == (4, 16)
    gate_up.assert_called_with(tup)


def test_ilu_fp8_moe_method_supports_prequantized_input_property() -> None:
    """Regression guard: supports_prequantized_input resolves bool, not property obj."""
    from types import SimpleNamespace

    from vllm_iluvatar.model_executor.layers.quantization.backends.fp4.fp8_moe import (
        IluFp8MoEMethod,
    )

    m_true = object.__new__(IluFp8MoEMethod)
    m_true._compute = SimpleNamespace(
        supports_prequantized_int8=True, selection=SimpleNamespace(layout="TN")
    )
    m_true.moe = SimpleNamespace(num_experts=256, ep_size=32)
    assert m_true.supports_prequantized_input is True

    m_false = object.__new__(IluFp8MoEMethod)
    m_false._compute = SimpleNamespace(supports_prequantized_int8=False)
    assert m_false.supports_prequantized_input is False


def test_glm_dsa_int8_kv_env_and_format_factors(monkeypatch) -> None:
    """INT8 main KV & INT8 indexer KV env vars propagate into compressed_kv format_factors."""
    from vllm_iluvatar.models.deepseek_v41 import compressed_kv

    monkeypatch.delenv("VLLM_ILU_GLM_DSA_INT8_KV", raising=False)
    monkeypatch.delenv("VLLM_ILU_INDEXER_KV_DTYPE", raising=False)
    assert ilu_envs.VLLM_ILU_GLM_DSA_INT8_KV is False
    base = compressed_kv.format_factors()
    assert "glm_dsa_int8_kv" not in base
    assert "glm_indexer_kv_dtype" not in base

    monkeypatch.setenv("VLLM_ILU_GLM_DSA_INT8_KV", "1")
    monkeypatch.setenv("VLLM_ILU_INDEXER_KV_DTYPE", "int8")
    assert ilu_envs.VLLM_ILU_GLM_DSA_INT8_KV is True
    assert glm_attn.resolve_glm_loop_indexer_kv_dtype() == "int8"
    factors = compressed_kv.format_factors()
    assert factors["glm_dsa_int8_kv"] == "i8g64_624b_v1"
    assert factors["glm_indexer_kv_dtype"] == "int8_page_grouped_132b_v1"


def test_glm_dsa_int8_kv_alignment_constants() -> None:
    """624B INT8 row + 2496B stride alignment satisfies both BLNHC (624) and 64B paged MQA."""
    assert glm_attn._GLM_DSA_INT8_ROW_BYTES == 624
    assert glm_attn._GLM_DSA_INT8_STRIDE_ALIGN == 2496
    assert glm_attn._GLM_DSA_INT8_STRIDE_ALIGN % 624 == 0
    assert glm_attn._GLM_DSA_INT8_STRIDE_ALIGN % 64 == 0
    assert (64 * glm_attn._GLM_DSA_INT8_ROW_BYTES) % 64 == 0
    assert (64 * 132) % 64 == 0


def test_glm_loop_mtp_head_defer_and_cpu_passthrough() -> None:
    """GlmLoopMTPHead defers head allocation and leaves CPU modules untouched."""
    from types import SimpleNamespace

    from vllm.config import VllmConfig, set_current_vllm_config

    from vllm_iluvatar.models.glm_loop import mtp as glm_loop_mtp

    cfg = SimpleNamespace(hidden_size=64, rms_norm_eps=1e-6, vocab_size=128)
    with set_current_vllm_config(VllmConfig()):
        head = glm_loop_mtp.GlmLoopMTPHead(cfg, defer_lm_head=True)
    assert head.head is None

    cpu_mod = torch.nn.Linear(64, 128, bias=False).to(torch.bfloat16)
    head.head = cpu_mod
    assert head.head is cpu_mod


@requires_cuda
def test_glm_loop_mtp_head_wraps_w8a8_draft_head_cuda(monkeypatch) -> None:
    """GlmLoopMTPHead.__setattr__ wraps CUDA BF16 lm_head with W8A8 draft proxy on ivcore11."""
    from types import SimpleNamespace

    from vllm.config import VllmConfig, set_current_vllm_config

    from vllm_iluvatar.models.glm5next import mtp as glm5next_mtp
    from vllm_iluvatar.models.glm_loop import mtp as glm_loop_mtp

    cfg = SimpleNamespace(hidden_size=64, rms_norm_eps=1e-6, vocab_size=128)
    with set_current_vllm_config(VllmConfig()):
        head = glm_loop_mtp.GlmLoopMTPHead(cfg, defer_lm_head=True)
    sentinel = torch.nn.Module()
    sentinel.weight = torch.empty((128, 64), dtype=torch.int8, device="cuda")
    called = []
    monkeypatch.setenv("VLLM_ILU_GLM5NEXT_DRAFT_HEAD_W8A8", "1")
    monkeypatch.setattr(glm_loop_mtp, "is_ivcore30", lambda: False)
    monkeypatch.setattr(
        glm5next_mtp,
        "_make_draft_head_w8a8",
        lambda mod: (called.append(mod), sentinel)[1],
    )
    cuda_mod = torch.nn.Linear(64, 128, bias=False).to(
        device="cuda", dtype=torch.bfloat16
    )
    head.head = cuda_mod
    assert len(called) == 1 and called[0] is cuda_mod
    assert head.head is sentinel


def test_glm_loop_breakable_cg_capture_flag_and_hooks(monkeypatch) -> None:
    """dp_utils capture state flag and Breakable PIECEWISE CG hooks exist and guard P2P."""
    from vllm_iluvatar.models.glm_loop import model as glm_model
    from vllm_iluvatar.v1.worker.gpu import cudagraph_utils

    assert cudagraph_utils.is_in_cudagraph_capture() is False
    monkeypatch.setattr(cudagraph_utils, "_IN_CUDAGRAPH_CAPTURE", True)
    assert cudagraph_utils.is_in_cudagraph_capture() is True

    # Ensure eager break hooks exist on Attention, MoE, and Model
    assert hasattr(glm_attn.GlmLoopAttention, "_indexer_and_attn_eager")
    assert hasattr(glm_model.GlmLoopMoE, "_forward_moe_eager")
    assert hasattr(glm_model.GlmLoopModel, "_loop_send_c0_eager")
    assert hasattr(glm_model.GlmLoopModel, "_loop_recv_cycle_eager")

    # During capture, loop P2P eager hooks must return cleanly without touching PP comm
    dummy_model = object.__new__(glm_model.GlmLoopModel)
    h = torch.zeros((4, 8), dtype=torch.bfloat16)
    r = torch.zeros((4, 8), dtype=torch.bfloat16)
    dummy_model._loop_send_c0_eager(h, r, dst=1, include_topk=False, num_tokens=4)
    dummy_model._loop_recv_cycle_eager(
        src=0, hidden_out=h, residual_out=r, lci_out=None, beta_out=None
    )


def test_chunked_w8a8_online_quant_equivalence() -> None:
    """Chunked row quantization in IluW8A8OnlineLinearMethod matches full-matrix FP32 quantization."""
    from vllm_iluvatar.model_executor.layers.quantization.compressed_tensors.schemes.ilu_compressed_tensors_w8a8_int8 import (
        IluW8A8OnlineLinearMethod,
    )

    torch.manual_seed(42)
    rows, cols = 5000, 64  # > 4096 to exercise multi-chunk loop
    w = torch.randn(rows, cols, dtype=torch.bfloat16)
    layer = torch.nn.Module()
    layer.register_parameter(
        "weight", torch.nn.Parameter(w.clone(), requires_grad=False)
    )

    from vllm.model_executor.layers.linear import UnquantizedLinearMethod

    method = IluW8A8OnlineLinearMethod(UnquantizedLinearMethod())
    captured = {}
    method.scheme.process_weights_after_loading = lambda lyr: captured.update(
        w=lyr.weight.data.clone(), s=lyr.weight_scale.data.clone()
    )
    method.process_weights_after_loading(layer)

    w_fp32 = w.float()
    ref_scale = w_fp32.abs().amax(dim=1, keepdim=True).clamp_min(1e-12) / 127.0
    ref_q = (w_fp32 / ref_scale).round().clamp(-127, 127).to(torch.int8)

    assert torch.equal(captured["w"], ref_q)
    torch.testing.assert_close(captured["s"], ref_scale, atol=0.0, rtol=0.0)


def test_glm_loop_mixed_region_pp2_and_pp3_plans() -> None:
    """Mixed-region multi-stage Looped-PP plans (e.g. PP2 42,36 & 38,40) cover exact 0..105 slots."""
    from types import SimpleNamespace

    from vllm_iluvatar.models.glm_loop.layout import GlmLoopLayout
    from vllm_iluvatar.models.glm_loop.pp_plan import (
        build_glm_loop_pp_plan,
        format_glm_loop_pp_split,
    )

    # Real GLM-5.4 indexer_types pattern: full at 0,4,8,...,26,30,34,38,42,46,50,54,...
    indexer_types = ["shared"] * 78
    for p in range(0, 26, 4):
        indexer_types[p] = "full"
    for p in range(26, 54, 4):
        indexer_types[p] = "full"
    for p in range(54, 78, 4):
        indexer_types[p] = "full"

    cfg = SimpleNamespace(
        loop_prelude_layers=26,
        loop_layers=28,
        loop_cycles=2,
        loop_coda_layers=24,
        indexer_types=indexer_types,
    )
    layout = GlmLoopLayout.from_config(cfg)

    for part, (exp_c0_r0, exp_c0_r1) in [
        ("42,36", (16, 12)),
        ("38,40", (12, 16)),
    ]:
        assert format_glm_loop_pp_split(layout, 2, part) == part
        p0 = build_glm_loop_pp_plan(layout, indexer_types, 0, 2, part)
        p1 = build_glm_loop_pp_plan(layout, indexer_types, 1, 2, part)

        assert p0.in_multi_stage_loop and p1.in_multi_stage_loop
        assert p0.is_first_loop_rank and not p0.is_last_loop_rank
        assert p1.is_last_loop_rank and not p1.is_first_loop_rank
        assert p0.owns_loop_gates and not p1.owns_loop_gates
        assert not p0.sends_topk and not p1.recvs_topk

        assert p0.prelude_slots == tuple(range(0, 26))
        assert len(p0.cycle0_slots) == exp_c0_r0
        assert len(p0.later_cycle_slots(1)) == exp_c0_r0
        assert p0.coda_slots == ()

        assert p1.prelude_slots == ()
        assert len(p1.cycle0_slots) == exp_c0_r1
        assert len(p1.later_cycle_slots(1)) == exp_c0_r1
        assert p1.coda_slots == tuple(range(82, 106))

        # Exact execution order across stages must equal PP=1 virtual slots 0..105.
        exec_order = (
            p0.prelude_slots
            + p0.cycle0_slots
            + p1.cycle0_slots
            + p0.later_cycle_slots(1)
            + p1.later_cycle_slots(1)
            + p1.coda_slots
        )
        assert exec_order == tuple(range(106))
        assert set(p0.owned_slots) | set(p1.owned_slots) == set(range(106))
        assert set(p0.owned_slots).isdisjoint(set(p1.owned_slots))

    # General PP=3 mixed split: Prelude(13) | Prelude+LoopA(29) | LoopB+Coda(36)
    p3_0 = build_glm_loop_pp_plan(layout, indexer_types, 0, 3, "13,29,36")
    p3_1 = build_glm_loop_pp_plan(layout, indexer_types, 1, 3, "13,29,36")
    p3_2 = build_glm_loop_pp_plan(layout, indexer_types, 2, 3, "13,29,36")
    assert not p3_0.in_multi_stage_loop
    assert p3_1.in_multi_stage_loop and p3_1.is_first_loop_rank
    assert p3_2.in_multi_stage_loop and p3_2.is_last_loop_rank
    assert (
        p3_0.owned_slots
        + p3_1.prelude_slots
        + p3_1.cycle0_slots
        + p3_2.cycle0_slots
        + p3_1.later_cycle_slots(1)
        + p3_2.later_cycle_slots(1)
        + p3_2.coda_slots
    ) == tuple(range(106))

    # Default PP=2 (partition_str=None) still produces aligned non-loopback 26,52.
    d0 = build_glm_loop_pp_plan(layout, indexer_types, 0, 2, None)
    d1 = build_glm_loop_pp_plan(layout, indexer_types, 1, 2, None)
    assert not d0.in_multi_stage_loop and not d1.in_multi_stage_loop
    assert (
        d0.end_physical - d0.start_physical,
        d1.end_physical - d1.start_physical,
    ) == (26, 52)


def test_loop_send_recv_eager_capture_guard_and_manager_detection(monkeypatch) -> None:
    """_loop_send_recv_eager zeroes buffers during capture and IluModelCudaGraphManager detects models."""
    from types import SimpleNamespace

    from vllm.config.compilation import CUDAGraphMode

    from vllm_iluvatar.models.glm_loop import model as glm_model
    from vllm_iluvatar.v1.worker.gpu import cudagraph_utils
    from vllm_iluvatar.v1.worker.gpu import cudagraph_utils as ilu_cg

    monkeypatch.setattr(cudagraph_utils, "_IN_CUDAGRAPH_CAPTURE", True)
    dummy_model = object.__new__(glm_model.GlmLoopModel)
    h = torch.ones((4, 8), dtype=torch.bfloat16)
    r = torch.ones((4, 8), dtype=torch.bfloat16)
    h_out = torch.full((4, 8), 7.0, dtype=torch.bfloat16)
    r_out = torch.full((4, 8), 7.0, dtype=torch.bfloat16)
    lci_out = torch.full((4, 8), 7.0, dtype=torch.bfloat16)
    beta_out = torch.full((4, 1), 7.0, dtype=torch.bfloat16)

    dummy_model._loop_send_recv_eager(
        h, r, 1, False, 4, 1, h_out, r_out, lci_out, beta_out
    )
    assert torch.all(h_out == 0)
    assert torch.all(r_out == 0)
    assert torch.all(lci_out == 0)
    assert torch.all(beta_out == 0)

    # Model detection handles both direct CausalLM and multimodal wrapper.
    causal_loop = SimpleNamespace(uses_breakable_full_cudagraph=True)
    causal_plain = SimpleNamespace(uses_breakable_full_cudagraph=False)
    mm_loop = SimpleNamespace(language_model=causal_loop)
    assert ilu_cg.model_uses_breakable_full_cudagraph(causal_loop) is True
    assert ilu_cg.model_uses_breakable_full_cudagraph(mm_loop) is True
    assert ilu_cg.model_uses_breakable_full_cudagraph(causal_plain) is False

    # Fail-fast if breakable CG env is disabled for multi-stage loop FULL CG.
    monkeypatch.setattr(ilu_cg, "is_breakable_cudagraph_enabled", lambda: False)
    seen = {}
    wrapped = ilu_cg.make_model_capture(
        lambda self, model: seen.setdefault("flag", self._ilu_breakable_full_cg)
    )
    mgr = SimpleNamespace(cudagraph_mode=CUDAGraphMode.FULL_DECODE_ONLY)
    with pytest.raises(RuntimeError, match="VLLM_USE_BREAKABLE_CUDAGRAPH=1"):
        wrapped(mgr, causal_loop)
    monkeypatch.setattr(ilu_cg, "is_breakable_cudagraph_enabled", lambda: True)
    wrapped(mgr, causal_loop)
    assert seen["flag"] is True
    assert mgr._ilu_breakable_full_cg is False


def test_glm_loop_mtp_head_defers_w8a8_during_init_and_pp_last_rank(
    monkeypatch,
) -> None:
    """Ensure GlmLoopMTPHead does not wrap ParallelLMHead before weight loading."""
    from types import SimpleNamespace

    import torch

    from vllm_iluvatar import envs as ilu_envs
    from vllm_iluvatar.models.glm_loop import mtp as glm_mtp

    class _DummyLMHead(torch.nn.Module):
        def __init__(self, vocab_size, hidden_size):
            super().__init__()
            self.weight = torch.nn.Parameter(torch.empty(vocab_size, hidden_size))

    class _DummyNorm(torch.nn.Module):
        def __init__(self, hidden_size, eps=1e-5):
            super().__init__()

    monkeypatch.setattr(glm_mtp, "GlmLoopRMSNorm", _DummyNorm)
    monkeypatch.setattr(glm_mtp, "ParallelLMHead", _DummyLMHead)
    monkeypatch.setattr(ilu_envs, "VLLM_ILU_GLM5NEXT_DRAFT_HEAD_W8A8", True)
    cfg = SimpleNamespace(hidden_size=16, vocab_size=32, rms_norm_eps=1e-5)

    # defer_lm_head=False must preserve raw ParallelLMHead for weight loading.
    head = glm_mtp.GlmLoopMTPHead(cfg, defer_lm_head=False)
    assert isinstance(head.head, _DummyLMHead)

    # defer_lm_head=True leaves head=None until target lm_head sharing.
    deferred = glm_mtp.GlmLoopMTPHead(cfg, defer_lm_head=True)
    assert deferred.head is None


@requires_cuda
def test_glm_loop_mtp_eh_proj_online_w8a8_and_fused_prequant():
    import ixformer.inference.functions as ixf_ops
    from vllm.model_executor.layers.linear import UnquantizedLinearMethod

    from vllm_iluvatar.ilu_util.arch import is_ivcore30
    from vllm_iluvatar.models.glm_loop.attention import unquantized_linear
    from vllm_iluvatar.models.glm_loop.mtp import _convert_draft_eh_proj_w8a8

    if is_ivcore30():
        pytest.skip("ivcore11 draft W8A8 eh_proj test")

    dev = torch.device("cuda")
    torch.manual_seed(42)
    hidden = 256

    class _FakeEhProj(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.weight = torch.nn.Parameter(
                torch.randn((hidden, 2 * hidden), device=dev, dtype=torch.bfloat16)
                * 0.02
            )
            self.bias = None
            self.return_bias = False
            self.quant_method = UnquantizedLinearMethod()

        def forward(self, x):
            return self.quant_method.apply(self, x, self.bias)

    eh_proj = _FakeEhProj()
    ref_weight = eh_proj.weight.detach().clone()

    assert _convert_draft_eh_proj_w8a8(eh_proj) is True
    # Idempotent on second call
    assert _convert_draft_eh_proj_w8a8(eh_proj) is False
    assert eh_proj.weight.dtype == torch.int8

    emb = torch.randn((6, hidden), device=dev, dtype=torch.bfloat16)
    prev = torch.randn((6, hidden), device=dev, dtype=torch.bfloat16)
    pos = torch.tensor([0, 5, 10, 15, 20, 25], device=dev, dtype=torch.int64)
    enorm_w = torch.ones(hidden, device=dev, dtype=torch.bfloat16)
    hnorm_w = torch.ones(hidden, device=dev, dtype=torch.bfloat16)
    eps = 1e-5

    # Fused 1-kernel INT8 path
    eh_q, eh_s = ixf_ops.mtp_enorm_hnorm_cat_int8(
        emb, prev, pos.contiguous(), enorm_w, hnorm_w, eps
    )
    out_w8a8_tuple = unquantized_linear(eh_proj, (eh_q, eh_s, emb.dtype))

    # Plain BF16 input fallback into W8A8 eh_proj
    emb_m = emb.masked_fill(pos.unsqueeze(-1) == 0, 0)
    eh_bf16 = torch.cat(
        (
            torch.nn.functional.rms_norm(
                emb_m.float(), (hidden,), enorm_w.float(), eps
            ).to(torch.bfloat16),
            torch.nn.functional.rms_norm(
                prev.float(), (hidden,), hnorm_w.float(), eps
            ).to(torch.bfloat16),
        ),
        dim=-1,
    )
    out_w8a8_bf16 = unquantized_linear(eh_proj, eh_bf16)
    out_ref = torch.nn.functional.linear(eh_bf16, ref_weight)

    cos_tuple = torch.nn.functional.cosine_similarity(
        out_w8a8_tuple.float().reshape(-1), out_ref.float().reshape(-1), dim=0
    ).item()
    cos_bf16 = torch.nn.functional.cosine_similarity(
        out_w8a8_bf16.float().reshape(-1), out_ref.float().reshape(-1), dim=0
    ).item()
    assert cos_tuple > 0.999
    assert cos_bf16 > 0.999


@requires_cuda
def test_glm_loop_mtp_get_top_tokens_matches_full_argmax_and_cleans_prequant():
    from vllm.model_executor.layers.vocab_parallel_embedding import (
        VocabParallelEmbeddingShardIndices,
    )

    from vllm_iluvatar.model_executor.kernels.linear.scaled_mm.ilu_fp8_block_scaled_mm import (
        lookup_activation_prequant,
        register_activation_prequant,
    )
    from vllm_iluvatar.models.glm_loop.mtp import GlmLoopMTPModel

    dev = torch.device("cuda")
    torch.manual_seed(7)
    batch, hidden, vocab = 4, 64, 2048
    weight = torch.randn((vocab, hidden), device=dev, dtype=torch.bfloat16)
    x = torch.randn((batch, hidden), device=dev, dtype=torch.bfloat16)

    # Inject an explicit tie on row 1 (col 50 == col 1500 == huge max -> lowest index 50 wins)
    class _FakeHead:
        tp_size = 1
        shard_indices = VocabParallelEmbeddingShardIndices(
            0, vocab, 0, vocab, 0, vocab, 0, vocab
        )

        class _QM:
            @staticmethod
            def apply(_layer, inp, bias=None):
                out = torch.nn.functional.linear(inp, weight, bias)
                out[1, 50] = 999.0
                out[1, 1500] = 999.0
                return out

        quant_method = _QM()

    layer = SimpleNamespace(
        shared_head=SimpleNamespace(head=_FakeHead()),
        _fp8_head_proxy=None,
        _last_head_prequant_ref=None,
    )
    mtp_model = object.__new__(GlmLoopMTPModel)
    mtp_model.config = SimpleNamespace(num_nextn_predict_layers=1)
    mtp_model.physical_layers = 78
    mtp_model.model = SimpleNamespace(layers={"78": layer})
    mtp_model.logits_processor = SimpleNamespace(
        scale=1.0,
        soft_cap=None,
        head_dtype=None,
        vocab_size=vocab,
        _apply_head=lambda h, inp, b: h.quant_method.apply(h, inp, bias=b),
    )

    # Register fake prequant ref and verify get_top_tokens unregisters it cleanly
    dummy_q = torch.zeros((batch, hidden), device=dev, dtype=torch.int8)
    dummy_s = torch.ones((batch, 1), device=dev, dtype=torch.float32)
    register_activation_prequant(x, dummy_q, dummy_s)
    layer._last_head_prequant_ref = (x, dummy_q, dummy_s)

    top_tokens = mtp_model.get_top_tokens(x)
    assert lookup_activation_prequant(x) is None
    assert layer._last_head_prequant_ref is None

    ref_logits = mtp_model.logits_processor._apply_head(layer.shared_head.head, x, None)
    ref_top = ref_logits.argmax(dim=-1)
    assert torch.equal(top_tokens, ref_top)
    assert top_tokens[1].item() == 50
