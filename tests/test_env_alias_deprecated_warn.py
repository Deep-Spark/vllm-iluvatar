# SPDX-License-Identifier: Apache-2.0
"""Legacy VLLM_* / hand-renamed aliases warn when set."""

from __future__ import annotations

import logging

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
    monkeypatch.setattr(ilu_envs, "_warned_deprecated", set())
    ilu_envs.apply()
    yield ilu_envs
    community_envs.disable_envs_cache()
    monkeypatch.setattr(ilu_envs, "_applied", False)


def test_mechanical_alias_warns_via_canonical_read(
    ilu_envs_applied, monkeypatch, caplog
):
    """Only ``VLLM_*`` set → reading ``VLLM_ILU_*`` still warns (legacy path)."""
    monkeypatch.delenv("VLLM_ILU_FORCE_NCCL_COMM", raising=False)
    monkeypatch.setenv("VLLM_FORCE_NCCL_COMM", "1")
    with caplog.at_level(logging.WARNING, logger="vllm_iluvatar.envs"):
        assert ilu_envs_applied.VLLM_ILU_FORCE_NCCL_COMM is True
    assert any(
        "VLLM_FORCE_NCCL_COMM is deprecated" in r.message
        and "VLLM_ILU_FORCE_NCCL_COMM" in r.message
        for r in caplog.records
    )


def test_mechanical_alias_warns_via_alias_getattr(
    ilu_envs_applied, monkeypatch, caplog
):
    monkeypatch.delenv("VLLM_ILU_FORCE_NCCL_COMM", raising=False)
    monkeypatch.setenv("VLLM_FORCE_NCCL_COMM", "1")
    with caplog.at_level(logging.WARNING, logger="vllm_iluvatar.envs"):
        assert ilu_envs_applied.VLLM_FORCE_NCCL_COMM is True
    assert any(
        "VLLM_FORCE_NCCL_COMM is deprecated" in r.message for r in caplog.records
    )


def test_nixl_device_mapping_not_registered(ilu_envs_applied):
    """Stay community-style ``VLLM_NIXL_*`` via os.getenv; not in plugin envs."""
    assert not hasattr(ilu_envs_applied, "VLLM_ILU_NIXL_DEVICE_MAPPING")
    assert not hasattr(ilu_envs_applied, "VLLM_NIXL_DEVICE_MAPPING")
    assert "VLLM_NIXL_DEVICE_MAPPING" not in ilu_envs_applied._ILU_ENV_ALIASES
    assert "VLLM_ILU_NIXL_DEVICE_MAPPING" not in ilu_envs_applied._ILU_ENV_VARS


@pytest.mark.parametrize(
    ("old", "canonical"),
    [
        ("VLLM_ILU_PP_ACT_FP8_FUSED", "VLLM_ILU_HYV4_PP_ACT_FP8"),
        ("VLLM_ILU_IHC_FP8_RES", "VLLM_ILU_HYV4_IHC_FP8_RES"),
        ("VLLM_ILU_HYV4_MOE_EXPAND_PREQUANT", "VLLM_ILU_MXFP4_MOE_PREQUANT"),
    ],
)
def test_hand_renamed_ilu_name_warns(
    ilu_envs_applied, monkeypatch, caplog, old, canonical
):
    """Only the old ILU name set → canonical True + deprecated warning."""
    monkeypatch.delenv(canonical, raising=False)
    monkeypatch.delenv(old, raising=False)
    monkeypatch.setenv(old, "1")
    with caplog.at_level(logging.WARNING, logger="vllm_iluvatar.envs"):
        assert getattr(ilu_envs_applied, old) is True
        assert getattr(ilu_envs_applied, canonical) is True
    assert any(
        f"{old} is deprecated" in r.message and canonical in r.message
        for r in caplog.records
    )


def test_alias_count_unchanged(ilu_envs_applied):
    # Mechanical from _ILU_ENV_VARS + tombstone legacy=True + 3 hand renames.
    # INDEXER stays canonical-only (no dead VLLM_INDEXER_KV_DTYPE alias).
    # NIXL_DEVICE_MAPPING is not registered (community-style os.getenv only).
    assert len(ilu_envs_applied._ILU_ENV_ALIASES) == 51
    assert "VLLM_NIXL_DEVICE_MAPPING" not in ilu_envs_applied._ILU_ENV_ALIASES
    assert "VLLM_INDEXER_KV_DTYPE" not in ilu_envs_applied._ILU_ENV_ALIASES


def test_indexer_mechanical_alias_not_registered(ilu_envs_applied, monkeypatch):
    """Bare VLLM_INDEXER_KV_DTYPE must not affect value or is_set(global)."""
    monkeypatch.delenv("VLLM_ILU_INDEXER_KV_DTYPE", raising=False)
    monkeypatch.delenv("VLLM_ILU_V41_INDEXER_KV_DTYPE", raising=False)
    monkeypatch.delenv("VLLM_ILU_DS4_INDEXER_KV_DTYPE", raising=False)
    monkeypatch.setenv("VLLM_INDEXER_KV_DTYPE", "bf16")
    assert ilu_envs_applied.VLLM_ILU_INDEXER_KV_DTYPE == ""
    assert not ilu_envs_applied.is_set("VLLM_ILU_INDEXER_KV_DTYPE")
    with pytest.raises(AttributeError):
        _ = ilu_envs_applied.VLLM_INDEXER_KV_DTYPE


def test_tombstone_legacy_alias_warns_once(ilu_envs_applied, monkeypatch, caplog):
    """VLLM_V41_* tombstone twin must not emit two deprecation lines."""
    monkeypatch.delenv("VLLM_ILU_V41_INDEXER_KV_DTYPE", raising=False)
    monkeypatch.delenv("VLLM_ILU_INDEXER_KV_DTYPE", raising=False)
    monkeypatch.delenv("VLLM_ILU_DS4_INDEXER_KV_DTYPE", raising=False)
    monkeypatch.setenv("VLLM_V41_INDEXER_KV_DTYPE", "int8")
    with caplog.at_level(logging.WARNING, logger="vllm_iluvatar.envs"):
        assert ilu_envs_applied.VLLM_ILU_INDEXER_KV_DTYPE == "int8"
        _ = ilu_envs_applied.VLLM_V41_INDEXER_KV_DTYPE
    dep = [r for r in caplog.records if "is deprecated" in r.message]
    assert len(dep) == 1
    assert "VLLM_V41_INDEXER_KV_DTYPE is deprecated" in dep[0].message
    assert "VLLM_ILU_INDEXER_KV_DTYPE" in dep[0].message
