# SPDX-License-Identifier: Apache-2.0
"""HYV4 DSA scale OS keys feed GLM canonical attrs; hy_v4 reads GLM names."""

from __future__ import annotations

import pytest


@pytest.fixture
def ilu_envs_applied(monkeypatch):
    import vllm.envs as community_envs

    import vllm_iluvatar.envs as ilu_envs

    monkeypatch.setattr(
        community_envs,
        "environment_variables",
        dict(community_envs.environment_variables),
    )
    community_envs.disable_envs_cache()
    monkeypatch.setattr(ilu_envs, "_applied", False)
    ilu_envs.apply()
    yield ilu_envs
    community_envs.disable_envs_cache()
    monkeypatch.setattr(ilu_envs, "_applied", False)


def test_hyv4_scale_feeds_glm_canonical(ilu_envs_applied, monkeypatch):
    monkeypatch.delenv("VLLM_ILU_GLM_DSA_FP8_KV_SCALE", raising=False)
    monkeypatch.setenv("VLLM_ILU_HYV4_DSA_FP8_KV_SCALE", "0.05")
    assert ilu_envs_applied.VLLM_ILU_GLM_DSA_FP8_KV_SCALE == "0.05"
    assert ilu_envs_applied.is_set("VLLM_ILU_GLM_DSA_FP8_KV_SCALE")


def test_glm_outranks_hyv4_scale(ilu_envs_applied, monkeypatch):
    monkeypatch.setenv("VLLM_ILU_GLM_DSA_FP8_KV_SCALE", "0.01")
    monkeypatch.setenv("VLLM_ILU_HYV4_DSA_FP8_KV_SCALE", "0.99")
    assert ilu_envs_applied.VLLM_ILU_GLM_DSA_FP8_KV_SCALE == "0.01"


def test_hy_v4_resolve_reads_glm_name(ilu_envs_applied, monkeypatch):
    from vllm_iluvatar.models.hy_v4.attention import _resolve_hyv4_fp8_kv_scale

    monkeypatch.delenv("VLLM_ILU_HYV4_DSA_FP8_KV_SCALE", raising=False)
    monkeypatch.setenv("VLLM_ILU_GLM_DSA_FP8_KV_SCALE", "0.03125")
    scale, source = _resolve_hyv4_fp8_kv_scale("layers.0")
    assert scale == pytest.approx(0.03125)
    assert source == "VLLM_ILU_GLM_DSA_FP8_KV_SCALE"


def test_hy_v4_resolve_still_honours_hyv4_os_key(ilu_envs_applied, monkeypatch):
    from vllm_iluvatar.models.hy_v4.attention import _resolve_hyv4_fp8_kv_scale

    monkeypatch.delenv("VLLM_ILU_GLM_DSA_FP8_KV_SCALE", raising=False)
    monkeypatch.setenv("VLLM_ILU_HYV4_DSA_FP8_KV_SCALE", "0.02")
    scale, source = _resolve_hyv4_fp8_kv_scale("layers.0")
    assert scale == pytest.approx(0.02)
    assert source == "VLLM_ILU_GLM_DSA_FP8_KV_SCALE"
