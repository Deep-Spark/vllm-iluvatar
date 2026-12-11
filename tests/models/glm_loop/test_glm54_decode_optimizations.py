# SPDX-License-Identifier: Apache-2.0
"""Unit tests for GLM-5.4 decode optimizations, env registry, VRAM guard, and dual-pool ixattn."""

from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch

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
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda dev: (100 * 1024 * 1024, 1 << 34))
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
    from ixformer.inference.functions.ops.attn.flash_mla_sparse.common import (
        ixattn_sparse,
    )

    class _FakeCudaTensor(torch.Tensor):
        @property
        def is_cuda(self) -> bool:
            return True

        @classmethod
        def __torch_function__(cls, func, types, args=(), kwargs=None):
            return super().__torch_function__(func, types, args, kwargs or {})

    calls = []

    def fake_fwd(op, q, kv, indices, scale, **kw):
        calls.append(
            (
                op,
                tuple(q.shape),
                tuple(kv.shape),
                tuple(indices.shape),
                tuple(kw["extra_kv"].shape),
                tuple(kw["extra_indices"].shape),
                kw["extra_topk_length"].tolist() if kw["extra_topk_length"] is not None else None,
            )
        )
        out = kw["output"]
        out.fill_(1.5)
        if kw["return_lse"]:
            return out, torch.zeros((q.shape[1], q.shape[0]), dtype=torch.float32)
        return out

    monkeypatch.setattr(ixattn_sparse, "flash_mla_sparse_fwd_ixattn", fake_fwd)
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
    assert [c[1][0] for c in calls] == [2, 2, 1]
    assert [c[6] for c in calls] == [[1, 2], [3, 4], [5]]


def test_has_per_channel_fp8_weight(monkeypatch):
    proj_1d = SimpleNamespace(
        weight=torch.zeros((64, 128), dtype=torch.float8_e4m3fn),
        weight_scale_inv=torch.ones((64,), dtype=torch.float32),
    )
    proj_2d = SimpleNamespace(
        weight=torch.zeros((128, 128), dtype=torch.float8_e4m3fn),
        weight_scale_inv=torch.ones((1, 1), dtype=torch.float32),
    )
    monkeypatch.setenv("VLLM_ILU_FP8_BLOCK_SCALED_NATIVE", "0")
    assert _has_per_channel_fp8_weight(proj_1d) is True
    assert _has_per_channel_fp8_weight(proj_2d) is False
    monkeypatch.setenv("VLLM_ILU_FP8_BLOCK_SCALED_NATIVE", "1")
    assert _has_per_channel_fp8_weight(proj_1d) is False
