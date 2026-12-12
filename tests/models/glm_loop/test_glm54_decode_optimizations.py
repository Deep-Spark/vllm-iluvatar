# SPDX-License-Identifier: Apache-2.0
"""Unit tests for GLM-5.4 decode optimizations, env registry, VRAM guard, and dual-pool ixattn."""

from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch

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

    monkeypatch.setattr(glm_attn, "_ixattn_extra_pool_supported", lambda: True)
    monkeypatch.setenv("VLLM_ILU_GLM_LOOP_FUSED_SWA", "1")
    assert glm_attn._can_use_fused_dual_ixattn(q, kv_a, kv_b, 1.0 / 16.0) is True
    # Wrong softmax scale rejected
    assert glm_attn._can_use_fused_dual_ixattn(q, kv_a, kv_b, 1.0 / 8.0) is False
    # Disabled via env rejected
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


def test_prepare_absorbed_weights_rejects_int8_kv_b_proj():
    attn = object.__new__(glm_attn.GlmLoopAttention)
    attn.heads = 2
    attn.nope = 128
    attn.value = 128
    attn.kv_rank = 512
    attn.indexer = None
    attn.kv_b_proj = SimpleNamespace(weight=torch.zeros((512, 512), dtype=torch.int8))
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
