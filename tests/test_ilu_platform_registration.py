# SPDX-License-Identifier: Apache-2.0
"""CPU-only tests for Iluvatar plugin registration wiring."""

from __future__ import annotations

import importlib
import os
import sys
from types import ModuleType, SimpleNamespace

import pytest

vllm_envs = importlib.import_module("vllm.envs")


@pytest.mark.parametrize(
    ("command", "should_load"),
    [
        ("from multiprocessing.resource_tracker import main;main(17)", False),
        (
            "from multiprocessing.spawn import spawn_main; spawn_main(pipe_handle=17)",
            True,
        ),
        (
            "from multiprocessing.resource_tracker import main;main(17); import vllm",
            True,
        ),
    ],
)
def test_early_patch_for_child_interpreter(monkeypatch, command, should_load):
    plugin = importlib.import_module("vllm_iluvatar")
    monkeypatch.setattr(sys, "orig_argv", [sys.executable, "-c", command])
    monkeypatch.delitem(
        sys.modules, "vllm_iluvatar._early_import_compat", raising=False
    )
    attempts = []
    monkeypatch.setattr(
        importlib.util,
        "spec_from_file_location",
        lambda name, path: attempts.append(name),
    )
    plugin._load_import_compat_patch()
    assert attempts == (["vllm_iluvatar._early_import_compat"] if should_load else [])


def test_dsa_indexer_prepare_env_reader_defaults_on(monkeypatch):
    name = "VLLM_ILU_GLM_DSA_INDEXER_PREPARE_FUSION"
    envs = importlib.import_module("vllm_iluvatar.envs")
    monkeypatch.setattr(
        vllm_envs, "environment_variables", dict(vllm_envs.environment_variables)
    )
    monkeypatch.delenv(name, raising=False)
    envs.apply()
    reader = vllm_envs.environment_variables[name]
    assert reader() is True
    monkeypatch.setenv(name, "0")
    assert reader() is False
    monkeypatch.setenv(name, "1")
    assert reader() is True


def test_compile_factors_distinguish_effective_ixformer_modes(monkeypatch):
    from ixformer.core import config

    name = "IXFORMER_USE_TORCH_OPS"
    envs = importlib.import_module("vllm_iluvatar.envs")
    monkeypatch.setattr(
        vllm_envs, "environment_variables", dict(vllm_envs.environment_variables)
    )
    monkeypatch.setenv(name, "1")
    envs.apply()

    with config.enable_torch_ops(False):
        without_torch_ops = vllm_envs.compile_factors()
    with config.enable_torch_ops(True):
        with_torch_ops = vllm_envs.compile_factors()
    assert without_torch_ops[name] is False
    assert with_torch_ops[name] is True


def test_compile_factors_include_ixformer_backend_override(monkeypatch):
    from ixformer.core import config

    envs = importlib.import_module("vllm_iluvatar.envs")
    monkeypatch.setattr(
        vllm_envs, "environment_variables", dict(vllm_envs.environment_variables)
    )
    name = "IXFORMER_KERNEL_BACKEND"
    monkeypatch.setattr(config, name, "fp8_per_channel_mm:torch")
    envs.apply()
    assert vllm_envs.compile_factors()[name] == "fp8_per_channel_mm:torch"


@pytest.mark.parametrize(
    "name",
    [
        "VLLM_ILU_MOE_AG_SHARED_OVERLAP",
        "VLLM_ILU_MOE_SHARED_ROUTED_OVERLAP",
        "VLLM_ILU_LINEAR_FP8",
        "VLLM_ILU_LM_HEAD_FP8",
    ],
)
def test_moe_all_gather_env_readers_are_opt_in(monkeypatch, name):
    envs = importlib.import_module("vllm_iluvatar.envs")
    monkeypatch.setattr(
        vllm_envs, "environment_variables", dict(vllm_envs.environment_variables)
    )
    monkeypatch.delenv(name, raising=False)
    envs.apply()
    reader = vllm_envs.environment_variables[name]
    assert reader() is False
    monkeypatch.setenv(name, "1")
    assert reader() is True
    monkeypatch.setenv(name, "0")
    assert reader() is False


@pytest.mark.parametrize(
    ("name", "default", "legacy"),
    [
        ("VLLM_ILU_HYV4_PREFILL_IHC", False, None),
        ("VLLM_ILU_HYV4_FUSED_Q_INT8", False, None),
        ("VLLM_ILU_HYV4_INT8_MLA_VALID_PREFIX", False, None),
        ("VLLM_ILU_HYV4_FUSED_GATE_INT8", False, "VLLM_ILU_HYV4_FUSE_GATE_POST_QUANT"),
        ("VLLM_ILU_HYV4_FUSE_QA_NORM_QUANT", True, None),
        ("VLLM_ILU_HYV4_FUSE_MLA_REMAP", True, None),
        ("VLLM_ILU_HYV4_FUSE_MLA_KV", True, None),
        ("VLLM_ILU_HYV4_PP_ACT_FP8", False, "VLLM_ILU_PP_ACT_FP8_FUSED"),
        ("VLLM_ILU_HYV4_IHC_FP8_RES", False, "VLLM_ILU_IHC_FP8_RES"),
        ("VLLM_ILU_MXFP4_MOE_PREQUANT", False, "VLLM_ILU_HYV4_MOE_EXPAND_PREQUANT"),
    ],
)
def test_hyv4_and_mxfp4_env_readers_registered(monkeypatch, name, default, legacy):
    envs = importlib.import_module("vllm_iluvatar.envs")
    monkeypatch.setattr(
        vllm_envs, "environment_variables", dict(vllm_envs.environment_variables)
    )
    monkeypatch.delenv(name, raising=False)
    if legacy is not None:
        monkeypatch.delenv(legacy, raising=False)
    envs.apply()
    registered = vllm_envs.environment_variables
    assert name in registered
    assert registered[name]() is default
    if legacy is not None:
        assert legacy in registered
        assert registered[legacy]() is default
        monkeypatch.setenv(legacy, "0" if default else "1")
        assert registered[name]() is not default
        monkeypatch.setenv(name, "1" if default else "0")
        assert registered[name]() is default


def test_legacy_hyv4_gate_passes_strict_validation(monkeypatch):
    from vllm_iluvatar import envs
    from vllm_iluvatar.platforms.ilu_platform import IluPlatform

    for key in list(os.environ):
        if key.startswith("VLLM_"):
            monkeypatch.delenv(key)
    envs.apply()
    monkeypatch.setenv("VLLM_ILU_HYV4_FUSE_GATE_POST_QUANT", "1")
    IluPlatform.validate_environ(hard_fail=True)
    assert envs.VLLM_ILU_HYV4_FUSED_GATE_INT8
    monkeypatch.setenv("VLLM_ILU_HYV4_FUSED_GATE_INT8", "0")
    assert not envs.VLLM_ILU_HYV4_FUSED_GATE_INT8


def test_new_ilu_env_readers_are_registered(monkeypatch):
    envs = importlib.import_module("vllm_iluvatar.envs")
    monkeypatch.setattr(
        vllm_envs,
        "environment_variables",
        dict(vllm_envs.environment_variables),
    )
    monkeypatch.delenv("VLLM_ILU_GDN_ATTN_BACKEND", raising=False)
    monkeypatch.delenv("VLLM_GDN_ATTN_BACKEND", raising=False)
    monkeypatch.delenv("VLLM_ILU_GLM_DSA_RMS_ROPE_FP8_KV", raising=False)
    monkeypatch.delenv("VLLM_ILU_FUSE_ACT_QUANT", raising=False)
    monkeypatch.delenv("VLLM_ILU_FUSE_NORM_QUANT", raising=False)
    monkeypatch.delenv("VLLM_ILU_FUSE_MOE_W13", raising=False)

    envs.apply()

    registered = vllm_envs.environment_variables
    assert (
        registered["VLLM_ILU_GDN_ATTN_BACKEND"] is registered["VLLM_GDN_ATTN_BACKEND"]
    )
    # Upstream FLA/vLLM getenv; must not be registered into plugin envs.
    assert "USE_DEFAULT_FLA_NORM" not in registered

    monkeypatch.setenv("VLLM_GDN_ATTN_BACKEND", "true")
    assert registered["VLLM_ILU_GDN_ATTN_BACKEND"]() is True
    monkeypatch.setenv("VLLM_ILU_GDN_ATTN_BACKEND", "0")
    assert registered["VLLM_ILU_GDN_ATTN_BACKEND"]() is False

    assert "VLLM_ILU_MOE_W4A8_DECODE_GEMM" not in registered
    assert "VLLM_GLM52_RMS_ROPE_FP8_KV" not in registered
    assert "VLLM_FUSE_NORM_QUANT" not in registered
    assert "VLLM_FUSE_MOE_W13" not in registered
    assert "VLLM_V41_PACKED_PREFILL_DISPATCH" not in registered

    monkeypatch.delenv("VLLM_ILU_V41_PACKED_PREFILL_DISPATCH", raising=False)
    packed_prefill_reader = registered["VLLM_ILU_V41_PACKED_PREFILL_DISPATCH"]
    assert packed_prefill_reader() is False
    monkeypatch.setenv("VLLM_ILU_V41_PACKED_PREFILL_DISPATCH", "1")
    assert packed_prefill_reader() is True
    monkeypatch.setenv("VLLM_ILU_V41_PACKED_PREFILL_DISPATCH", "0")
    assert packed_prefill_reader() is False

    rms_rope_reader = registered["VLLM_ILU_GLM_DSA_RMS_ROPE_FP8_KV"]
    assert rms_rope_reader() is True
    monkeypatch.setenv("VLLM_ILU_GLM_DSA_RMS_ROPE_FP8_KV", "0")
    assert rms_rope_reader() is False

    fuse_act = registered["VLLM_ILU_FUSE_ACT_QUANT"]
    fuse_norm = registered["VLLM_ILU_FUSE_NORM_QUANT"]
    fuse_w13 = registered["VLLM_ILU_FUSE_MOE_W13"]
    assert fuse_norm() is True
    assert fuse_w13() is True
    monkeypatch.setenv("VLLM_ILU_FUSE_NORM_QUANT", "0")
    monkeypatch.setenv("VLLM_ILU_FUSE_MOE_W13", "0")
    assert fuse_norm() is False
    assert fuse_w13() is False
    assert fuse_act() is True
    monkeypatch.setenv("VLLM_ILU_FUSE_ACT_QUANT", "0")
    assert fuse_act() is False
    monkeypatch.setenv("VLLM_ILU_FUSE_ACT_QUANT", "1")
    assert fuse_act() is True
    assert fuse_norm() is False


@pytest.mark.parametrize(
    ("name", "default", "enabled"),
    [
        ("VLLM_ILU_V41_PREFILL_UNSORTED", False, True),
        ("VLLM_ILU_V41_PACKED_INT8_DISPATCH", False, True),
        ("VLLM_ILU_V41_MOE_SKIP_SORT", False, True),
        ("VLLM_ILU_V41_PREFILL_SCORE_MASK", False, True),
        ("VLLM_ILU_V41_FUSED_Q_QUANT", True, False),
        ("VLLM_ILU_V41_FP8_NORM_SMALL_BATCH", True, False),
    ],
)
def test_v41_optimization_envs_have_canonical_and_legacy_readers(
    monkeypatch, name, default, enabled
):
    envs = importlib.import_module("vllm_iluvatar.envs")
    monkeypatch.setattr(
        vllm_envs, "environment_variables", dict(vllm_envs.environment_variables)
    )
    canonical = name
    legacy = "VLLM_" + name[len("VLLM_ILU_") :]
    monkeypatch.delenv(canonical, raising=False)
    monkeypatch.delenv(legacy, raising=False)
    envs.apply()

    registered = vllm_envs.environment_variables
    assert canonical in registered
    assert legacy in registered
    assert registered[canonical]() is default

    monkeypatch.setenv(legacy, "1" if enabled else "0")
    assert registered[canonical]() is enabled
    monkeypatch.setenv(canonical, "0" if enabled else "1")
    assert registered[canonical]() is not enabled


def test_v41_string_env_reader_prefers_canonical_name(monkeypatch):
    envs = importlib.import_module("vllm_iluvatar.envs")
    monkeypatch.setattr(
        vllm_envs, "environment_variables", dict(vllm_envs.environment_variables)
    )
    canonical = "VLLM_ILU_V41_PREFILL_PP_QUANT_SENDERS"
    legacy = "VLLM_V41_PREFILL_PP_QUANT_SENDERS"
    monkeypatch.setenv(legacy, "0, 1")
    monkeypatch.delenv(canonical, raising=False)
    envs.apply()
    reader = vllm_envs.environment_variables[canonical]
    assert reader() == "0, 1"
    monkeypatch.setenv(canonical, "all")
    assert reader() == "all"


@pytest.mark.parametrize(
    ("is_ivcore30", "expected"),
    [(True, True), (False, False)],
    ids=["ivcore30", "other-arch"],
)
def test_gdn_backend_default_follows_arch(monkeypatch, is_ivcore30, expected):
    envs = importlib.import_module("vllm_iluvatar.envs")
    monkeypatch.setattr(
        vllm_envs,
        "environment_variables",
        dict(vllm_envs.environment_variables),
    )
    monkeypatch.delenv("VLLM_ILU_GDN_ATTN_BACKEND", raising=False)
    monkeypatch.delenv("VLLM_GDN_ATTN_BACKEND", raising=False)
    # Patch the name bound in envs (from-import), not ilu_util.arch.
    monkeypatch.setattr(envs, "is_ivcore30", lambda: is_ivcore30)

    envs.apply()

    reader = vllm_envs.environment_variables["VLLM_ILU_GDN_ATTN_BACKEND"]
    assert reader() is expected


def test_register_attention_backends_gates_gdn_backend(monkeypatch):
    platform = importlib.import_module("vllm_iluvatar.platforms.ilu_platform")
    monkeypatch.setattr(platform, "_ATTN_BACKENDS_REGISTERED", False)

    flash_attn = SimpleNamespace(name="FLASH_ATTN")
    flashmla = SimpleNamespace(name="FLASHMLA")
    flashmla_sparse = SimpleNamespace(name="FLASHMLA_SPARSE")
    flashmla_sparse_dsv4 = SimpleNamespace(name="FLASHMLA_SPARSE_DSV4")
    gdn_attn = SimpleNamespace(name="GDN_ATTN")
    calls = []

    registry = ModuleType("vllm.v1.attention.backends.registry")
    registry.AttentionBackendEnum = SimpleNamespace(
        FLASH_ATTN=flash_attn,
        FLASHMLA=flashmla,
        FLASHMLA_SPARSE=flashmla_sparse,
        FLASHMLA_SPARSE_DSV4=flashmla_sparse_dsv4,
    )
    registry.MambaAttentionBackendEnum = SimpleNamespace(GDN_ATTN=gdn_attn)
    registry.register_backend = lambda member, path, is_mamba=False: calls.append(
        (member, path, is_mamba)
    )
    monkeypatch.setitem(sys.modules, registry.__name__, registry)

    monkeypatch.setattr(vllm_envs, "VLLM_ILU_GDN_ATTN_BACKEND", False, raising=False)
    platform.register_attention_backends()

    assert [call[0] for call in calls] == [
        flash_attn,
        flashmla,
        flashmla_sparse,
        flashmla_sparse_dsv4,
    ]
    assert all(call[2] is False for call in calls)

    calls.clear()
    monkeypatch.setattr(platform, "_ATTN_BACKENDS_REGISTERED", False)
    monkeypatch.setattr(vllm_envs, "VLLM_ILU_GDN_ATTN_BACKEND", True, raising=False)
    platform.register_attention_backends()

    assert calls[-1] == (
        gdn_attn,
        "vllm_iluvatar.v1.attention.backends.ilu_gdn_attn.IluGDNAttentionBackend",
        True,
    )


def test_register_platform_applies_envs_before_attention_backends(monkeypatch):
    plugin = importlib.import_module("vllm_iluvatar")
    calls = []

    monkeypatch.setitem(sys.modules, "ixformer", ModuleType("ixformer"))
    monkeypatch.setattr(
        plugin, "_load_import_compat_patch", lambda: calls.append("compat")
    )
    monkeypatch.delenv(plugin.STARTUP_PATCH_ENV, raising=False)

    fake_envs = ModuleType("vllm_iluvatar.envs")
    fake_envs.apply = lambda: calls.append("envs")
    monkeypatch.setitem(sys.modules, fake_envs.__name__, fake_envs)

    fake_platform = ModuleType("vllm_iluvatar.platforms.ilu_platform")
    fake_platform.register_attention_backends = lambda: calls.append("backends")
    monkeypatch.setitem(sys.modules, fake_platform.__name__, fake_platform)

    fake_hooks = ModuleType("vllm_iluvatar.ilu_patch.patch_platform_import_hooks")
    fake_hooks.register_platform_import_hooks = lambda: calls.append("hooks")
    monkeypatch.setitem(sys.modules, fake_hooks.__name__, fake_hooks)

    assert plugin.register_platform() == (
        "vllm_iluvatar.platforms.ilu_platform.IluPlatform"
    )
    assert os.environ[plugin.STARTUP_PATCH_ENV] == "1"
    assert calls == ["compat", "envs", "backends", "hooks"]


def test_linear_fp8_gemm_min_m_env_reader(monkeypatch):
    name = "VLLM_ILU_LINEAR_FP8_GEMM_MIN_M"
    envs = importlib.import_module("vllm_iluvatar.envs")
    monkeypatch.setattr(
        vllm_envs, "environment_variables", dict(vllm_envs.environment_variables)
    )
    monkeypatch.delenv(name, raising=False)
    envs.apply()
    reader = vllm_envs.environment_variables[name]
    assert reader() == 16
    monkeypatch.setenv(name, "8")
    assert reader() == 8
    monkeypatch.setenv(name, "0")
    assert reader() == 1


@pytest.mark.parametrize(
    "name",
    [
        "VLLM_ILU_MIX_QUANTIZATION_TYPE",
        "VLLM_MIX_QUANTIZATION_TYPE",
        "VLLM_ILU_DS4_MQA_QUANT_TYPE",
        "VLLM_ILU_NIXL_HOST_DTYPE",
        "VLLM_ILU_NIXL_WRITE_USE_HOST_BUFFER",
        "VLLM_ILU_NIXL_DS32_QUANT_AFTER_TRANSFER",
    ],
)
def test_removed_envs_are_unknown(monkeypatch, name):
    from vllm_iluvatar import envs
    from vllm_iluvatar.platforms.ilu_platform import IluPlatform

    envs.apply()
    assert name not in vllm_envs.environment_variables
    assert not hasattr(envs, name)
    for key in list(os.environ):
        if key.startswith("VLLM_"):
            monkeypatch.delenv(key)
    IluPlatform.validate_environ(hard_fail=True)
    monkeypatch.setenv(name, "1")
    IluPlatform.validate_environ(hard_fail=False)
    with pytest.raises(ValueError, match=name):
        IluPlatform.validate_environ(hard_fail=True)
