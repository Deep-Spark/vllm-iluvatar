# SPDX-License-Identifier: Apache-2.0
"""CPU contract tests for INT8 KV CLI hook, schema validation, and worker checks."""

from __future__ import annotations

import importlib.util
import os
import pathlib
import subprocess
import sys
import types
from dataclasses import dataclass
from types import SimpleNamespace
from typing import Literal, get_args

import pytest

from vllm_iluvatar.config.ilu_kv import (
    get_int8_kv_plan,
    parse_ilu_kv_options,
    resolve_int8_kv_plan,
    verify_int8_kv_plan_on_worker,
)

REPO_ROOT = pathlib.Path(__file__).resolve().parents[2]


def _load_paged_int8_config_module():
    path = REPO_ROOT / "vllm_iluvatar" / "ilu_patch" / "patch_paged_int8_config.py"
    spec = importlib.util.spec_from_file_location("_test_patch_paged_int8_config", path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    # Temporarily stub import_hook when ilu_patch/__init__.py cannot import vllm
    # on bare CPU, then restore sys.modules so real-vLLM tests stay unpolluted.
    saved = {
        k: sys.modules.get(k)
        for k in ("vllm_iluvatar.ilu_patch", "vllm_iluvatar.ilu_patch.import_hook")
    }
    try:
        if "vllm_iluvatar.ilu_patch.import_hook" not in sys.modules:
            fake_hook = types.ModuleType("vllm_iluvatar.ilu_patch.import_hook")
            fake_hook.register = lambda *a, **k: None
            sys.modules.setdefault(
                "vllm_iluvatar.ilu_patch", types.ModuleType("vllm_iluvatar.ilu_patch")
            )
            sys.modules["vllm_iluvatar.ilu_patch.import_hook"] = fake_hook
        spec.loader.exec_module(mod)
    finally:
        for k, prev in saved.items():
            if prev is None:
                sys.modules.pop(k, None)
            else:
                sys.modules[k] = prev
    return mod


def _make_fake_cache_module(*, with_pydantic_fields: bool = True):
    mod = types.ModuleType("vllm.config.cache")
    CacheDType = Literal["auto", "bfloat16", "fp8"]
    mod.CacheDType = CacheDType

    @dataclass
    class CacheConfig:
        cache_dtype: CacheDType = "auto"
        block_size: int = 16

    if with_pydantic_fields:
        CacheConfig.__pydantic_fields__ = {
            "cache_dtype": SimpleNamespace(annotation=CacheDType)
        }
    mod.CacheConfig = CacheConfig
    return mod


def _make_vllm_config(
    *,
    architectures: list[str],
    cache_dtype: str = "int8",
    block_size: int | None = 16,
    additional_config: dict | None = None,
    dp_size: int = 1,
    pp_size: int = 1,
    tp_size: int = 1,
    pcp_size: int = 1,
    dcp_size: int = 1,
    kv_transfer_config=None,
    hisparse_config=None,
    cudagraph_mode: str = "NONE",
):
    return SimpleNamespace(
        model_config=SimpleNamespace(
            architectures=architectures,
            architecture=architectures[0] if architectures else None,
            dtype="bfloat16",
            hf_config=SimpleNamespace(architectures=architectures),
            hf_text_config=SimpleNamespace(
                linear_num_heads=64,
                linear_head_dim=128,
                linear_conv_kernel_dim=4,
                num_hidden_layers=2,
                index_topk=2048,
                layer_types=["deepseek_sparse_attention", "deepseek_sparse_attention"],
            ),
        ),
        cache_config=SimpleNamespace(
            cache_dtype=cache_dtype,
            block_size=block_size,
            mamba_cache_dtype="auto",
            mamba_ssm_cache_dtype="auto",
            mamba_cache_mode="align",
            mamba_block_size=block_size,
            mamba_page_size_padded=None,
        ),
        parallel_config=SimpleNamespace(
            data_parallel_size=dp_size,
            pipeline_parallel_size=pp_size,
            tensor_parallel_size=tp_size,
            prefill_context_parallel_size=pcp_size,
            decode_context_parallel_size=dcp_size,
        ),
        compilation_config=SimpleNamespace(cudagraph_mode=cudagraph_mode),
        attention_config=SimpleNamespace(hisparse_config=hisparse_config),
        kv_transfer_config=kv_transfer_config,
        speculative_config=None,
        additional_config=additional_config,
    )


def test_cli_hook_adds_int8_idempotently():
    hook_mod = _load_paged_int8_config_module()
    mod = _make_fake_cache_module()
    rebuilt = []

    hook_mod._add_paged_int8_cache_dtype(
        mod, rebuild_fn=lambda cls, force=False: rebuilt.append((cls, force))
    )

    assert get_args(mod.CacheDType) == ("auto", "bfloat16", "fp8", "int8")
    assert mod.CacheConfig.__annotations__["cache_dtype"] is mod.CacheDType
    assert (
        mod.CacheConfig.__pydantic_fields__["cache_dtype"].annotation is mod.CacheDType
    )
    assert mod.CacheConfig.__dataclass_fields__["cache_dtype"].type is mod.CacheDType
    assert rebuilt == [(mod.CacheConfig, True)]

    # Idempotent repeat does not rebuild again.
    hook_mod._add_paged_int8_cache_dtype(
        mod, rebuild_fn=lambda cls, force=False: rebuilt.append((cls, force))
    )
    assert rebuilt == [(mod.CacheConfig, True)]


def test_cli_hook_validates_schema_and_rolls_back_on_rebuild_failure():
    hook_mod = _load_paged_int8_config_module()
    bad_mod = types.ModuleType("vllm.config.cache")
    bad_mod.CacheDType = str
    bad_mod.CacheConfig = object
    with pytest.raises(RuntimeError, match="unexpected args"):
        hook_mod._add_paged_int8_cache_dtype(bad_mod)

    mod = _make_fake_cache_module()
    orig_dtype = mod.CacheDType
    orig_ann = mod.CacheConfig.__annotations__["cache_dtype"]
    orig_pydantic_ann = mod.CacheConfig.__pydantic_fields__["cache_dtype"].annotation
    orig_dc_type = mod.CacheConfig.__dataclass_fields__["cache_dtype"].type

    def _boom(_cls, force=False):
        del force
        raise RuntimeError("synthetic pydantic rebuild failure")

    with pytest.raises(RuntimeError, match="Rollback rebuild also failed"):
        hook_mod._add_paged_int8_cache_dtype(mod, rebuild_fn=_boom)

    assert mod.CacheDType is orig_dtype
    assert mod.CacheConfig.__annotations__["cache_dtype"] is orig_ann
    assert (
        mod.CacheConfig.__pydantic_fields__["cache_dtype"].annotation
        is orig_pydantic_ann
    )
    assert mod.CacheConfig.__dataclass_fields__["cache_dtype"].type is orig_dc_type


def test_cli_hook_rebuild_false_does_not_publish_dtype():
    hook_mod = _load_paged_int8_config_module()
    mod = _make_fake_cache_module()
    original = mod.CacheDType
    original_annotation = mod.CacheConfig.__annotations__["cache_dtype"]
    outcomes = iter((False, True))
    with pytest.raises(RuntimeError, match="Original schema restored"):
        hook_mod._add_paged_int8_cache_dtype(
            mod, rebuild_fn=lambda *_a, **_kw: next(outcomes)
        )
    assert mod.CacheDType is original
    assert mod.CacheConfig.__annotations__["cache_dtype"] is original_annotation


def test_patch_import_compat_isolates_paged_int8_hook_exception():
    # Run in an isolated subprocess so module-load side effects never pop or
    # reload native extensions (e.g. torch._C) inside the pytest process.
    compat_path = REPO_ROOT / "vllm_iluvatar" / "ilu_patch" / "patch_import_compat.py"
    script = f"""
import importlib.util, sys, types

spec = importlib.util.spec_from_file_location("_test_patch_import_compat", {str(compat_path)!r})
assert spec is not None and spec.loader is not None
mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mod)

fake_envs = types.ModuleType("vllm_iluvatar.envs")
fake_envs.VLLM_ILU_ENABLE_FLY_REJECTION = False
sys.modules["vllm_iluvatar.envs"] = fake_envs

called = []
mod._applied = False
mod._ensure_symm_mem_ops_registered = lambda: called.append("symm_ops")
mod._stub_symmetric_memory = lambda: called.append("stub_symm")
mod._disable_unsupported_symmetric_memory = lambda: called.append("disable_symm")
mod._register_paged_int8_config_hook = lambda: (_ for _ in ()).throw(
    RuntimeError("injected hook failure")
)
mod._patch_minimax_m3_nvidia_entrypoints = lambda: called.append("minimax_shim")
mod._install_import_shims = lambda: called.append("import_shims")
mod._register_import_hooks = lambda: called.append("import_hooks")
mod._load_native_torch_ops = lambda: called.append("native_ops")
mod._define_missing_torch_c_compile_schema_ops = lambda: called.append("compile_schema")
mod._patch_stream_tls = lambda: called.append("stream_tls")

mod.apply()

expected = [
    "symm_ops",
    "stub_symm",
    "disable_symm",
    "minimax_shim",
    "import_shims",
    "import_hooks",
    "native_ops",
    "compile_schema",
    "stream_tls",
]
assert called == expected, (called, expected)
"""
    env = dict(os.environ)
    env["VLLM_ILUVATAR_ENABLE_STARTUP_PATCH"] = "0"
    existing = env.get("PYTHONPATH", "")
    env["PYTHONPATH"] = (
        f"{REPO_ROOT}{os.pathsep}{existing}" if existing else str(REPO_ROOT)
    )
    proc = subprocess.run(
        [sys.executable, "-c", script],
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"stdout={proc.stdout}\nstderr={proc.stderr}"


@pytest.mark.parametrize(
    "legacy_env,value",
    [
        ("VLLM_ILU_FLASH_ATTN_QUANT_TYPE", "KVINT8"),
        ("VLLM_FLASH_ATTN_QUANT_TYPE", "KINT8"),
        ("VLLM_ILU_MLA_ATTN_QUANT_TYPE", "INT8"),
        ("VLLM_MLA_ATTN_QUANT_TYPE", "INT8"),
    ],
)
def test_cli_int8_and_legacy_quant_env_conflict_fails_fast(
    monkeypatch, legacy_env, value
):
    monkeypatch.setenv(legacy_env, value)
    cfg = _make_vllm_config(architectures=["HYV4ForCausalLM"], cache_dtype="int8")
    with pytest.raises(ValueError, match="Cannot combine --kv-cache-dtype int8"):
        resolve_int8_kv_plan(cfg)


def test_ilu_kv_options_rejected_without_int8_cache_dtype():
    cfg = _make_vllm_config(
        architectures=["Glm5NextForCausalLM"],
        cache_dtype="auto",
        additional_config={"ilu_kv": {"pool4": True}},
    )
    with pytest.raises(ValueError, match="requires --kv-cache-dtype int8"):
        resolve_int8_kv_plan(cfg)


def test_ilu_kv_schema_validation_rejects_invalid_fields():
    cfg_unknown = _make_vllm_config(
        architectures=["HYV4ForCausalLM"],
        additional_config={"ilu_kv": {"unknown_key": 1}},
    )
    with pytest.raises(ValueError, match="Unknown additional_config.ilu_kv fields"):
        parse_ilu_kv_options(cfg_unknown)

    cfg_ver = _make_vllm_config(
        architectures=["HYV4ForCausalLM"],
        additional_config={"ilu_kv": {"schema_version": 2}},
    )
    with pytest.raises(ValueError, match="schema_version"):
        parse_ilu_kv_options(cfg_ver)

    cfg_mode = _make_vllm_config(
        architectures=["Step5ForCausalLM"],
        additional_config={"ilu_kv": {"scale_mode": "invalid"}},
    )
    with pytest.raises(ValueError, match="scale_mode"):
        parse_ilu_kv_options(cfg_mode)

    cfg_pool4 = _make_vllm_config(
        architectures=["Glm5NextForCausalLM"],
        additional_config={"ilu_kv": {"pool4": "yes"}},
    )
    with pytest.raises(ValueError, match="pool4 must be a bool"):
        parse_ilu_kv_options(cfg_pool4)

    # Disallowed model option (pool4 is GLM-only, rejected on HYV4).
    cfg_disallowed = _make_vllm_config(
        architectures=["HYV4ForCausalLM"],
        additional_config={"ilu_kv": {"pool4": True}},
    )
    with pytest.raises(ValueError, match="does not support additional_config.ilu_kv"):
        resolve_int8_kv_plan(cfg_disallowed)


@pytest.mark.parametrize(
    "unregistered_arch",
    [
        "LlamaForCausalLM",
        "Qwen2ForCausalLM",
        "MiniMaxM3SparseForCausalLM",  # mxfp8 variant does not declare INT8 KV
    ],
)
def test_unregistered_model_fails_fast_under_int8(unregistered_arch):
    cfg = _make_vllm_config(architectures=[unregistered_arch], cache_dtype="int8")
    with pytest.raises(ValueError, match="not supported for architecture"):
        resolve_int8_kv_plan(cfg)


def test_authoritative_single_architecture_lookup_rejects_ambiguity():
    # Selected model_config.architecture wins cleanly without candidate guessing.
    cfg_selected = _make_vllm_config(
        architectures=["LlamaForCausalLM", "HYV4ForCausalLM"],
        cache_dtype="int8",
    )
    cfg_selected.model_config.architecture = "LlamaForCausalLM"
    with pytest.raises(ValueError, match="not supported for architecture"):
        resolve_int8_kv_plan(cfg_selected)

    # Ambiguous candidate list with no selected model_config.architecture fails fast.
    cfg_ambiguous = _make_vllm_config(
        architectures=["LlamaForCausalLM", "HYV4ForCausalLM"],
        cache_dtype="int8",
    )
    cfg_ambiguous.model_config.architecture = None
    with pytest.raises(ValueError, match="Ambiguous model architectures"):
        resolve_int8_kv_plan(cfg_ambiguous)

    # Companion-plane models reject --disable-hybrid-kv-cache-manager at config time.
    cfg_step5 = _make_vllm_config(
        architectures=["Step5ForCausalLM"],
        cache_dtype="int8",
        block_size=16,
        additional_config={
            "ilu_kv": {"scale_mode": "static", "scale_path": "/scales/v.json"}
        },
    )
    cfg_step5.scheduler_config = SimpleNamespace(disable_hybrid_kv_cache_manager=True)
    with pytest.raises(ValueError, match="disable-hybrid-kv-cache-manager"):
        resolve_int8_kv_plan(cfg_step5)


def test_bf16_negative_control_ignores_retired_experimental_env_vars(monkeypatch):
    retired = {
        "VLLM_ILU_STEP5_MR_INT8_GQA": "1",
        "VLLM_ILU_STEP5_V_SCALE_MODE": "dynamic",
        "VLLM_ILU_STEP5_V_SCALE_DIR": "/tmp/unused",
        "VLLM_ILU_STEP5_SHARED_KV_POOL": "1",
        "VLLM_ILU_GLM_INT8_SCALE_MODE": "first",
        "VLLM_ILU_GLM_INT8_SCALE_DIR": "/tmp/unused",
        "VLLM_ILU_GLM_INT8_POOL4": "1",
        "VLLM_ILU_MINIMAX_MR_INT8_CALIBRATION_DIR": "/tmp/unused",
        "VLLM_ILU_MINIMAX_MR_INT8_SCALE_DIR": "/tmp/unused",
    }
    for k, v in retired.items():
        monkeypatch.setenv(k, v)

    for arch in (
        "Step5ForCausalLM",
        "Glm5NextForCausalLM",
        "DeepseekV41ForCausalLM",
        "HYV4ForCausalLM",
        "IluMiniMaxM3SparseForCausalLM",
    ):
        cfg = _make_vllm_config(architectures=[arch], cache_dtype="bfloat16")
        assert resolve_int8_kv_plan(cfg) is None
        assert get_int8_kv_plan(cfg) is None


def test_descriptor_lookup_and_plan_resolution_import_zero_heavy_modules():
    """Verify in a fresh interpreter that all 5 descriptors + GLM hybrid aligner
    run purely in Python with zero torch / vllm / ixformer / model imports."""
    script = """
import sys
from dataclasses import dataclass
from types import SimpleNamespace
from vllm_iluvatar.config.ilu_kv import (
    KvPlan, get_int8_kv_plan, registered_int8_kv_descriptors, resolve_int8_kv_plan,
)
from vllm_iluvatar.models.glm5next.kv_descriptor import (
    align_glm5next_int8_hybrid_block_size,
)

descs = registered_int8_kv_descriptors()
assert len(descs) == 11, len(descs)

def mk(arch, bs=16, ilu_kv=None):
    return SimpleNamespace(
        model_config=SimpleNamespace(
            architectures=[arch],
            architecture=arch,
            dtype="bfloat16",
            hf_config=SimpleNamespace(architectures=[arch]),
            hf_text_config=SimpleNamespace(
                linear_num_heads=64, linear_head_dim=128, linear_conv_kernel_dim=4,
                num_hidden_layers=2, sparse_attention_config={"sparse_attention_freq": [1, 1]},
                index_topk=2048, layer_types=["deepseek_sparse_attention"] * 2,
            ),
        ),
        cache_config=SimpleNamespace(
            cache_dtype="int8",
            block_size=bs,
            mamba_cache_dtype="auto",
            mamba_ssm_cache_dtype="auto",
            mamba_cache_mode="align",
            mamba_block_size=bs,
            mamba_page_size_padded=None,
            user_specified_mamba_block_size=False,
            prefix_match_unit=None,
        ),
        parallel_config=SimpleNamespace(
            data_parallel_size=1,
            tensor_parallel_size=2,
            pipeline_parallel_size=1,
            prefill_context_parallel_size=1,
            decode_context_parallel_size=1,
        ),
        compilation_config=SimpleNamespace(cudagraph_mode="NONE"),
        attention_config=SimpleNamespace(hisparse_config=None),
        kv_transfer_config=None,
        speculative_config=None,
        additional_config={"ilu_kv": ilu_kv} if ilu_kv else None,
    )

for cfg in (
    mk("Step5ForCausalLM", 16, {"scale_mode": "static", "scale_path": "/s.json"}),
    mk("Glm5NextForCausalLM", 64),
    mk("DeepseekV41ForCausalLM", 64),
    mk("HYV4ForCausalLM", 64),
    mk("IluMiniMaxM3SparseForCausalLM", 128, {"scale_mode": "static", "scale_path": "/s"}),
):
    plan = resolve_int8_kv_plan(cfg)
    assert isinstance(plan, KvPlan)
    assert get_int8_kv_plan(cfg) is plan
    if plan.model_id == "glm5next":
        align_glm5next_int8_hybrid_block_size(cfg, plan, 128)
        assert cfg.cache_config.block_size >= 128

heavy = [
    m for m in sys.modules
    if m in ("torch", "ixformer", "vllm")
    or m.startswith(("torch.", "ixformer.", "vllm."))
]
assert not heavy, f"Heavy imports leaked into pure-Python config path: {heavy}"
"""
    env = dict(os.environ)
    # Disable any container-installed vllm_iluvatar .pth startup hook so we
    # test only the imports performed by our pure-Python config/descriptor path.
    env["VLLM_ILUVATAR_ENABLE_STARTUP_PATCH"] = "0"
    existing = env.get("PYTHONPATH", "")
    env["PYTHONPATH"] = (
        f"{REPO_ROOT}{os.pathsep}{existing}" if existing else str(REPO_ROOT)
    )
    proc = subprocess.run(
        [sys.executable, "-c", script],
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"stdout={proc.stdout}\nstderr={proc.stderr}"


def test_worker_verification_checks_fingerprint_arch_connector_and_capabilities():
    cfg = _make_vllm_config(architectures=["HYV4ForCausalLM"], cache_dtype="int8")
    plan = resolve_int8_kv_plan(cfg)
    assert plan is not None

    # Valid ivcore11 worker with required capability succeeds.
    verified = verify_int8_kv_plan_on_worker(
        cfg,
        arch_getter=lambda: "ivcore11",
        capability_checker=lambda cap: cap == "decode_sparse_mla_mr_int8",
    )
    assert verified is plan

    # Wrong GPU arch (TG300 / ivcore30) rejected.
    with pytest.raises(ValueError, match="requires architecture"):
        verify_int8_kv_plan_on_worker(
            cfg,
            arch_getter=lambda: "ivcore30",
            capability_checker=lambda _cap: True,
        )

    # Missing L2 semantic capability rejected.
    with pytest.raises(RuntimeError, match="missing IxFormer/ixattn capabilities"):
        verify_int8_kv_plan_on_worker(
            cfg,
            arch_getter=lambda: "ivcore11",
            capability_checker=lambda _cap: False,
        )

    # Unverified KV connector rejected even if mutated after engine check.
    cfg_conn = _make_vllm_config(architectures=["HYV4ForCausalLM"], cache_dtype="int8")
    resolve_int8_kv_plan(cfg_conn)
    cfg_conn.kv_transfer_config = SimpleNamespace(kv_connector="UnverifiedConnector")
    with pytest.raises(ValueError, match="kv_transfer_config"):
        verify_int8_kv_plan_on_worker(
            cfg_conn,
            arch_getter=lambda: "ivcore11",
            capability_checker=lambda _cap: True,
        )

    # Tampered fingerprint rejected.
    object.__setattr__(plan, "fingerprint", "0" * 24)
    with pytest.raises(RuntimeError, match="fingerprint mismatch"):
        verify_int8_kv_plan_on_worker(
            cfg,
            arch_getter=lambda: "ivcore11",
            capability_checker=lambda _cap: True,
        )
