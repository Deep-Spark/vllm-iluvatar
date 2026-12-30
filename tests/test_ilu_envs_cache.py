# SPDX-License-Identifier: Apache-2.0
"""Cache lifecycle for vllm_iluvatar.envs after apply / enable_envs_cache."""

from __future__ import annotations

import importlib
from unittest.mock import patch

import pytest
import vllm.envs as community_envs


@pytest.fixture
def ilu_envs(monkeypatch):
    """Fresh apply state with an isolated community registry copy."""
    ilu = importlib.import_module("vllm_iluvatar.envs")
    monkeypatch.setattr(
        community_envs,
        "environment_variables",
        dict(community_envs.environment_variables),
    )
    community_envs.disable_envs_cache()
    monkeypatch.setattr(ilu, "_applied", False)
    yield ilu
    community_envs.disable_envs_cache()
    monkeypatch.setattr(ilu, "_applied", False)


@pytest.mark.parametrize(
    "mode,trace,enabled,limit",
    [
        ("", "", False, 0),
        ("true", "  ", True, 0),
        ("yes", "invalid", True, 0),
        ("ON", "-1", True, 0),
        ("1", "7", True, 7),
        ("off", "0", False, 0),
    ],
)
def test_eagle_proof_env_registration(ilu_envs, mode, trace, enabled, limit):
    from vllm.platforms.interface import Platform

    name = "VLLM_ILU_GLM5NEXT_REFRESH_EAGLE_PROOF"
    ilu_envs.apply()
    with patch.dict("os.environ", {name: mode, name + "_TRACE": trace}, clear=True):
        Platform.validate_environ(hard_fail=True)
        assert ilu_envs.VLLM_ILU_GLM5NEXT_REFRESH_EAGLE_PROOF is enabled
        assert limit == ilu_envs.VLLM_ILU_GLM5NEXT_REFRESH_EAGLE_PROOF_TRACE


def test_getattr_before_apply_reads_local(ilu_envs, monkeypatch):
    name = "VLLM_ILU_PATCH_VERBOSE"
    monkeypatch.delenv(name, raising=False)
    assert ilu_envs._applied is False
    assert getattr(ilu_envs, name) is False
    monkeypatch.setenv(name, "1")
    assert getattr(ilu_envs, name) is True


def test_getattr_rejects_unregistered_community_name(ilu_envs):
    with pytest.raises(AttributeError, match="VLLM_USE_FLASHINFER_SAMPLER"):
        _ = ilu_envs.VLLM_USE_FLASHINFER_SAMPLER


def test_apply_delegates_then_falls_back_when_registry_replaced(ilu_envs, monkeypatch):
    name = "VLLM_ILU_PATCH_VERBOSE"
    monkeypatch.delenv(name, raising=False)
    ilu_envs.apply()
    assert ilu_envs._applied is True
    assert name in community_envs.environment_variables
    assert getattr(ilu_envs, name) is False

    monkeypatch.setenv(name, "1")
    # Live until community cache is enabled.
    assert getattr(ilu_envs, name) is True
    assert getattr(community_envs, name) is True

    # Simulate a test that restored / replaced the community registry.
    monkeypatch.setattr(community_envs, "environment_variables", {})
    assert getattr(ilu_envs, name) is True  # local fallback


def test_enable_envs_cache_freezes_both_paths(ilu_envs, monkeypatch):
    name = "VLLM_ILU_PATCH_VERBOSE"
    monkeypatch.delenv(name, raising=False)
    ilu_envs.apply()
    assert getattr(ilu_envs, name) is False

    ilu_envs.enable_envs_cache()
    monkeypatch.setenv(name, "1")
    assert getattr(ilu_envs, name) is False
    assert getattr(community_envs, name) is False

    ilu_envs.disable_envs_cache()
    assert getattr(ilu_envs, name) is True
    assert getattr(community_envs, name) is True


def test_is_set_stays_live_after_cache(ilu_envs, monkeypatch):
    name = "VLLM_ILU_PATCH_VERBOSE"
    monkeypatch.delenv(name, raising=False)
    ilu_envs.apply()
    ilu_envs.enable_envs_cache()
    assert ilu_envs.is_set(name) is False
    monkeypatch.setenv(name, "1")
    assert ilu_envs.is_set(name) is True
    assert getattr(ilu_envs, name) is False


@pytest.mark.parametrize("architecture", ["ivcore11", "ivcore30", "ivcore10", None])
@pytest.mark.parametrize("requested", [False, True])
def test_dsv41_perf_requires_supported_arch(
    ilu_envs, monkeypatch, architecture, requested
):
    from vllm_iluvatar.ilu_util import arch

    monkeypatch.setattr(arch, "cuda_arch", lambda: architecture)
    monkeypatch.setenv("VLLM_ILU_DSV41_PERF", str(int(requested)))
    monkeypatch.delenv("VLLM_MOE_SKIP_PADDING", raising=False)
    monkeypatch.delenv("VLLM_ILU_V41_TARGET_VOCAB_GREEDY", raising=False)
    monkeypatch.delenv("VLLM_V41_TARGET_VOCAB_GREEDY", raising=False)
    ilu_envs.apply()
    cq = requested and architecture == "ivcore30"
    assert community_envs.VLLM_MOE_SKIP_PADDING is cq
    assert community_envs.VLLM_ILU_V41_TARGET_VOCAB_GREEDY is cq
    monkeypatch.setenv("VLLM_MOE_SKIP_PADDING", "0")
    monkeypatch.setenv("VLLM_ILU_V41_TARGET_VOCAB_GREEDY", "0")
    ilu_envs.apply()
    assert not community_envs.VLLM_MOE_SKIP_PADDING
    assert not community_envs.VLLM_ILU_V41_TARGET_VOCAB_GREEDY
    expected = requested and architecture in ("ivcore11", "ivcore30")
    assert community_envs.VLLM_ILU_DSV41_PERF is expected
    assert ilu_envs.VLLM_ILU_DSV41_PERF is expected


@pytest.mark.parametrize(
    "suffix",
    [
        "DRAFT_MARKOV_BOUNDS",
        "DRAFT_CONTEXT_KV",
        "DECODE_FMHADSA",
        "GROUPED_SWA",
        "TARGET_VOCAB_GREEDY",
    ],
)
def test_v41_native_decode_switches_honor_legacy_names(ilu_envs, monkeypatch, suffix):
    name, legacy = f"VLLM_ILU_V41_{suffix}", f"VLLM_V41_{suffix}"
    monkeypatch.delenv(name, raising=False)
    monkeypatch.delenv(legacy, raising=False)
    ilu_envs.apply()
    assert getattr(community_envs, name) is False
    monkeypatch.setenv(legacy, "1")
    assert getattr(community_envs, name) is True
    monkeypatch.setenv(name, "0")
    assert getattr(community_envs, name) is False


def test_packed_int8_decode_is_canonical_only(ilu_envs, monkeypatch):
    canonical = "VLLM_ILU_MOE_PACKED_INT8_DECODE"
    legacy = "VLLM_MOE_PACKED_INT8_DECODE"
    monkeypatch.delenv(canonical, raising=False)
    monkeypatch.delenv(legacy, raising=False)
    ilu_envs.apply()
    assert legacy not in community_envs.environment_variables
    assert getattr(community_envs, canonical) is False
    monkeypatch.setenv(legacy, "1")
    assert getattr(community_envs, canonical) is False
    monkeypatch.setenv(canonical, "1")
    assert getattr(community_envs, canonical) is True


@pytest.mark.parametrize("architecture", ["ivcore30", "ivcore11"])
def test_glm5next_sequence_parallel_default_true_with_override(
    ilu_envs, monkeypatch, architecture
):
    from vllm_iluvatar.ilu_util import arch

    monkeypatch.delenv("VLLM_ILU_GLM5NEXT_SEQUENCE_PARALLEL", raising=False)
    monkeypatch.setattr(arch, "cuda_arch", lambda: architecture)
    ilu_envs.apply()
    assert community_envs.VLLM_ILU_GLM5NEXT_SEQUENCE_PARALLEL is True
    assert ilu_envs.VLLM_ILU_GLM5NEXT_SEQUENCE_PARALLEL is True
    monkeypatch.setenv("VLLM_ILU_GLM5NEXT_SEQUENCE_PARALLEL", "0")
    assert community_envs.VLLM_ILU_GLM5NEXT_SEQUENCE_PARALLEL is False
    assert ilu_envs.VLLM_ILU_GLM5NEXT_SEQUENCE_PARALLEL is False


def test_glm5next_triton_fg_proj_is_canonical_only(ilu_envs, monkeypatch):
    canonical = "VLLM_ILU_GLM5NEXT_TRITON_FG_PROJ"
    legacy = "VLLM_GLM5NEXT_TRITON_FG_PROJ"
    monkeypatch.delenv(canonical, raising=False)
    monkeypatch.delenv(legacy, raising=False)
    ilu_envs.apply()
    assert legacy not in community_envs.environment_variables
    assert getattr(community_envs, canonical) is True
    assert getattr(ilu_envs, canonical) is True
    monkeypatch.setenv(canonical, "0")
    assert getattr(community_envs, canonical) is False
    assert getattr(ilu_envs, canonical) is False


@pytest.mark.parametrize(
    "name",
    ["VLLM_ILU_DETERMINISTIC_AR", "VLLM_ILU_FP32_ROUTER_GATE"],
)
def test_qwen4_deterministic_envs_default_off_and_canonical_only(
    ilu_envs, monkeypatch, name
):
    monkeypatch.delenv(name, raising=False)
    ilu_envs.apply()
    assert getattr(community_envs, name) is False
    assert getattr(ilu_envs, name) is False

    monkeypatch.setenv(name, "")
    assert getattr(ilu_envs, name) is False
    monkeypatch.setenv(name, "1")
    assert getattr(ilu_envs, name) is True
    monkeypatch.setenv(name, "off")
    assert getattr(ilu_envs, name) is False

    monkeypatch.setenv(name, "1")
    community_envs.enable_envs_cache()
    assert getattr(ilu_envs, name) is True
    monkeypatch.setenv(name, "0")
    assert getattr(ilu_envs, name) is True


@pytest.mark.parametrize("architecture", ["ivcore11", "ivcore30", "ivcore10", None])
def test_v2_pp_token_p2p_defaults_on_ivcore11_only(ilu_envs, monkeypatch, architecture):
    from vllm_iluvatar.ilu_util import arch

    name = "VLLM_ILU_ENABLE_V2_PP_TOKEN_P2P"
    monkeypatch.delenv(name, raising=False)
    monkeypatch.setattr(arch, "cuda_arch", lambda: architecture)
    ilu_envs.apply()
    expected = architecture == "ivcore11"
    assert getattr(community_envs, name) is expected
    assert getattr(ilu_envs, name) is expected

    # Blank value falls back to the architecture default.
    monkeypatch.setenv(name, "   ")
    assert getattr(community_envs, name) is expected
    assert getattr(ilu_envs, name) is expected

    # Explicit overrides win without consulting arch detection.
    def _boom():
        raise AssertionError("cuda_arch should not be queried on explicit override")

    monkeypatch.setattr(arch, "cuda_arch", _boom)
    monkeypatch.setenv(name, "0")
    assert getattr(community_envs, name) is False
    assert getattr(ilu_envs, name) is False

    monkeypatch.setenv(name, "1")
    assert getattr(community_envs, name) is True
    assert getattr(ilu_envs, name) is True

    # enable_envs_cache() freezes the resolved value across both namespaces and patch check.
    from vllm_iluvatar.ilu_patch.general_patches.distributed import patch_pp_utils

    monkeypatch.setattr(arch, "cuda_arch", lambda: architecture)
    community_envs.enable_envs_cache()
    assert getattr(community_envs, name) is True
    assert getattr(ilu_envs, name) is True
    assert patch_pp_utils._token_p2p_enabled() is True
    monkeypatch.setenv(name, "0")
    assert getattr(community_envs, name) is True
    assert getattr(ilu_envs, name) is True
    assert patch_pp_utils._token_p2p_enabled() is True


def test_decoder_replay_registration_and_gating(ilu_envs, monkeypatch):
    from vllm_iluvatar.ilu_util import arch
    from vllm_iluvatar.platforms.ilu_platform import IluPlatform

    monkeypatch.setattr(arch, "is_ivcore30", lambda: True)
    flag = "VLLM_ILU_V41_DECODER_REPLAY"
    keep = "VLLM_ILU_V41_DECODER_REPLAY_KEEP"
    with (
        patch.dict("os.environ", {flag: "true", keep: "invalid"}, clear=True),
        monkeypatch.context() as env,
    ):
        ilu_envs.apply()
        IluPlatform.validate_environ(hard_fail=True)
        assert {flag, keep} <= community_envs.environment_variables.keys()
        assert ilu_envs.VLLM_ILU_V41_DECODER_REPLAY_KEEP is None
        env.setenv("VLLM_ILU_DSV41_PERF", "1")
        with pytest.raises(ValueError, match=keep):
            _ = ilu_envs.VLLM_ILU_V41_DECODER_REPLAY_KEEP
        env.delenv(keep)
        assert ilu_envs.VLLM_ILU_V41_DECODER_REPLAY_KEEP is None
        env.setenv(keep, "140")
        assert community_envs.VLLM_ILU_V41_DECODER_REPLAY is True
        assert ilu_envs.VLLM_ILU_V41_DECODER_REPLAY_KEEP == 140
        env.setenv(flag, "0")
        assert ilu_envs.VLLM_ILU_V41_DECODER_REPLAY_KEEP is None
