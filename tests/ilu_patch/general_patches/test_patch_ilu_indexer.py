# SPDX-License-Identifier: Apache-2.0
import pytest

from vllm_iluvatar.v1.attention.backends.mla import ilu_indexer


def test_baseline_matches_installed_community_build(monkeypatch):
    monkeypatch.setenv("VLLM_ILU_PATCH_CHECK_FINGERPRINT", "1")
    ilu_indexer._check_community_build()


def test_community_build_drift_fails(monkeypatch):
    monkeypatch.setenv("VLLM_ILU_PATCH_CHECK_FINGERPRINT", "1")
    monkeypatch.setattr(ilu_indexer, "_COMMUNITY_BUILD_SOURCE_SHA", "0" * 64)
    with pytest.raises(RuntimeError, match="community .* source changed"):
        ilu_indexer._check_community_build()


def test_fingerprint_switch_skips_check(monkeypatch):
    monkeypatch.setenv("VLLM_ILU_PATCH_CHECK_FINGERPRINT", "0")
    monkeypatch.setattr(ilu_indexer, "_COMMUNITY_BUILD_SOURCE_SHA", "0" * 64)
    ilu_indexer._check_community_build()
