# SPDX-License-Identifier: Apache-2.0
"""Static hygiene, cold-start lazy-import, and legacy-compat non-regression tests."""

from __future__ import annotations

import ast
import importlib.util
import os
import pathlib
import subprocess
import sys

REPO_ROOT = pathlib.Path(__file__).resolve().parents[2]
PKG_ROOT = REPO_ROOT / "vllm_iluvatar"

_NEW_L2_INT8_SYMBOLS = {
    "store_mla_int8_paged_cache",
    "flash_mla_sparse_with_int8_kvcache",
    "flash_mla_sparse_with_int8_kvcache_workspace_size",
    "paged_gqa_int8",
    "paged_gqa_int8_workspace_size",
    "paged_fmha_int8",
    "quantize_and_cache_qkv_int8",
    "minimax_m3_int8_dsa",
    "minimax_m3_int8_dsa_workspace_size",
    "minimax_m3_int8_dsa_metadata_shapes",
    "qkv_rope_quant_insert_int8",
    "rope_quant_insert_int8",
}

_RETIRED_EXPERIMENTAL_ENVS = (
    "VLLM_ILU_STEP5_MR_INT8_GQA",
    "VLLM_ILU_STEP5_V_SCALE_MODE",
    "VLLM_ILU_STEP5_V_SCALE_DIR",
    "VLLM_ILU_STEP5_SHARED_KV_POOL",
    "VLLM_ILU_GLM_INT8_SCALE_MODE",
    "VLLM_ILU_GLM_INT8_SCALE_DIR",
    "VLLM_ILU_GLM_INT8_POOL4",
    "VLLM_ILU_MINIMAX_MR_INT8_CALIBRATION_DIR",
    "VLLM_ILU_MINIMAX_MR_INT8_CALIBRATION_MIN_PREFILL",
    "VLLM_ILU_MINIMAX_MR_INT8_SCALE_DIR",
)


def _parse(rel_path: str) -> ast.Module:
    path = PKG_ROOT / rel_path
    return ast.parse(path.read_text(encoding="utf-8"), filename=str(path))


def test_zero_top_level_l2_int8_imports_in_resident_backends():
    """Fixes P0-01: non-INT8 BF16/FP8 cold-start on BI150/TG300 must never
    require new L2 INT8 symbols at module import time."""
    resident_modules = (
        "platforms/ilu_platform.py",
        "v1/attention/backends/ilu_flash_attn.py",
        "v1/attention/backends/mla/ilu_flashmla_sparse.py",
        "models/hy_v4/flashmla_sparse.py",
        "model_executor/layers/attention/mla_attention.py",
    )
    for rel in resident_modules:
        tree = _parse(rel)
        for node in tree.body:
            if isinstance(node, ast.ImportFrom):
                imported = {alias.name for alias in node.names}
                overlap = imported & _NEW_L2_INT8_SYMBOLS
                assert not overlap, (
                    f"{rel} top-level imports new L2 INT8 ops: {overlap}"
                )
                mod = node.module or ""
                for forbidden_mod in (
                    "paged_gqa_int8",
                    "paged_fmha_int8",
                    "flash_mla_sparse_with_int8_kvcache",
                    "paged_writers",
                    "int8_dsa",
                    "cache.int8",
                ):
                    assert forbidden_mod not in mod, (
                        f"{rel} top-level imports L2 INT8 module {mod!r}"
                    )


def test_l2_int8_imports_use_locked_full_paths_only():
    """Ensure NO L3 module imports new/model-specific INT8 ops from top-level
    ``ixformer.inference.functions``."""
    allowed_prefixes = (
        "ixformer.inference.functions.ops.attn.paged.int8.paged_gqa_int8",
        "ixformer.inference.functions.ops.attn.paged.int8.paged_fmha_int8",
        "ixformer.inference.functions.ops.attn.flash_mla_sparse.int8.flash_mla_sparse_with_int8_kvcache",
        "ixformer.inference.functions.ops.kv_cache.int8.paged_writers",
        "ixformer.inference.functions.ops.kv_cache.int8.paged_layout",
        "ixformer.inference.functions.models.deepseek_v41.cache.int8.swa",
        "ixformer.inference.functions.models.deepseek_v41.cache.int8.history",
        "ixformer.inference.functions.models.minimax_m3.sparse.int8.int8_dsa",
        "ixformer.inference.functions.models.minimax_m3.indexer.float.indexer",
    )
    found_symbols: set[str] = set()
    for py_file in PKG_ROOT.rglob("*.py"):
        tree = ast.parse(py_file.read_text(encoding="utf-8"), filename=str(py_file))
        for node in ast.walk(tree):
            if isinstance(node, ast.ImportFrom):
                imported = {alias.name for alias in node.names}
                hit = imported & _NEW_L2_INT8_SYMBOLS
                if hit:
                    mod = node.module or ""
                    assert mod.startswith(allowed_prefixes), (
                        f"{py_file.relative_to(REPO_ROOT)} imports {sorted(hit)} "
                        f"from non-locked module {mod!r}"
                    )
                    found_symbols.update(hit)
    assert {
        "paged_gqa_int8",
        "paged_gqa_int8_workspace_size",
        "paged_fmha_int8",
        "quantize_and_cache_qkv_int8",
        "store_mla_int8_paged_cache",
        "flash_mla_sparse_with_int8_kvcache",
        "flash_mla_sparse_with_int8_kvcache_workspace_size",
        "qkv_rope_quant_insert_int8",
        "rope_quant_insert_int8",
        "minimax_m3_int8_dsa",
        "minimax_m3_int8_dsa_workspace_size",
        "minimax_m3_int8_dsa_metadata_shapes",
    } <= found_symbols

    # Also verify MiniMax-M3 float indexer uses the locked full-path import.
    index_decode_src = (
        PKG_ROOT / "models" / "minimax_m3" / "index_decode.py"
    ).read_text(encoding="utf-8")
    assert (
        "ixformer.inference.functions.models.minimax_m3.indexer.float"
        in index_decode_src
    )
    assert "index_decode_workspace_size" in index_decode_src


def test_cold_start_import_smoke_without_new_l2_int8_symbols():
    """Verify cold-start imports succeed when new L2 INT8 modules are absent."""
    env = os.environ.copy()
    env["PYTHONPATH"] = str(REPO_ROOT) + (
        os.pathsep + env["PYTHONPATH"] if env.get("PYTHONPATH") else ""
    )
    has_torch = importlib.util.find_spec("torch") is not None
    has_vllm_runtime = has_torch and (importlib.util.find_spec("vllm") is not None)
    target_modules = [
        "vllm_iluvatar.config.ilu_kv",
        "vllm_iluvatar.v1.core.companion_kv",
        "vllm_iluvatar.v1.attention.paged_int8",
    ]
    if has_vllm_runtime:
        target_modules.extend(
            [
                "vllm",
                "vllm_iluvatar.platforms.ilu_platform",
                "vllm_iluvatar.v1.attention.backends.mla.ilu_flashmla_sparse",
                "vllm_iluvatar.models.hy_v4.flashmla_sparse",
            ]
        )

    code = f"""
import importlib, sys, types

if not {has_torch!r}:
    fake_torch = types.ModuleType("torch")
    fake_torch.Tensor = object
    fake_torch.device = object
    fake_torch.dtype = object
    sys.modules["torch"] = fake_torch

BLOCKED = (
    "ixformer.inference.functions.ops.attn.paged.int8.paged_fmha_int8",
    "ixformer.inference.functions.ops.attn.paged.int8.paged_gqa_int8",
    "ixformer.inference.functions.ops.attn.flash_mla_sparse.int8",
    "ixformer.inference.functions.ops.kv_cache.int8.paged_writers",
    "ixformer.inference.functions.ops.kv_cache.int8.paged_layout",
    "ixformer.inference.functions.models.deepseek_v41.cache.int8",
    "ixformer.inference.functions.models.minimax_m3.sparse.int8",
)

class _BlockNewL2:
    def find_spec(self, fullname, path=None, target=None):
        if any(fullname == b or fullname.startswith(b + ".") for b in BLOCKED):
            frame = sys._getframe(1)
            while frame is not None:
                mod_name = frame.f_globals.get("__name__", "")
                if mod_name == "ixformer.inference.functions":
                    return None
                if mod_name.startswith("vllm_iluvatar."):
                    raise ImportError(
                        f"Simulated default-pin absence of {{fullname}} imported by {{mod_name}}"
                    )
                frame = frame.f_back
            raise ImportError(f"Simulated default-pin absence of {{fullname}}")
        return None

sys.meta_path.insert(0, _BlockNewL2())
for mod in {target_modules!r}:
    importlib.import_module(mod)

# Simulate old ixformer.inference.ixattn_backend lacking the new decode_* probes
# when verifying fail-closed capability queries.
fake_backend = types.ModuleType("ixformer.inference.ixattn_backend")
sys.modules["ixformer.inference.ixattn_backend"] = fake_backend
if "ixformer.inference" in sys.modules:
    setattr(sys.modules["ixformer.inference"], "ixattn_backend", fake_backend)
from vllm_iluvatar.v1.attention.paged_int8 import has_ixattn_capability
assert has_ixattn_capability("decode_gqa_mr_int8_d192") is False
assert has_ixattn_capability("decode_sparse_mla_mr_int8") is False
"""
    env["VLLM_ILUVATAR_ENABLE_STARTUP_PATCH"] = "0"
    proc = subprocess.run(
        [sys.executable, "-c", code],
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, (
        f"Cold-start import smoke failed (rc={proc.returncode}):\n"
        f"stdout:\n{proc.stdout}\nstderr:\n{proc.stderr}"
    )


def test_flash_attn_does_not_claim_global_int8_and_platform_avoids_model_registry():
    # IluFlashAttentionBackend must NOT advertise global 'int8' (Step-5 owns its subclass).
    fa_tree = _parse("v1/attention/backends/ilu_flash_attn.py")
    for node in fa_tree.body:
        if isinstance(node, ast.ClassDef) and node.name == "IluFlashAttentionBackend":
            for stmt in node.body:
                if (
                    isinstance(stmt, ast.AnnAssign)
                    and isinstance(stmt.target, ast.Name)
                    and stmt.target.id == "supported_kv_cache_dtypes"
                ):
                    dtypes = ast.literal_eval(stmt.value)
                    assert "int8" not in dtypes

    # IluPlatform must NOT import ModelRegistry.resolve_model_cls for INT8 alignment.
    plat_src = (PKG_ROOT / "platforms" / "ilu_platform.py").read_text(encoding="utf-8")
    assert "resolve_model_cls" not in plat_src


def test_deepseek_v4_wo_a_binds_abi_at_load_time_without_forward_typeerror_retry():
    tree = _parse(
        "model_executor/layers/quantization/backends/grouped_bmm/deepseek_v4_wo_a.py"
    )
    fn_names = {n.name for n in tree.body if isinstance(n, ast.FunctionDef)}
    assert "_w8a8_supports_batched_scales" in fn_names
    assert "_bind_w8a8_grouped_kernel" in fn_names

    # Load-time binding MUST happen in process_weights_after_loading, and
    # apply_quantized must have ZERO try/except retry or ABI probing.
    pw_src = (
        PKG_ROOT
        / "model_executor"
        / "layers"
        / "quantization"
        / "backends"
        / "grouped_bmm"
        / "deepseek_v4_wo_a.py"
    ).read_text(encoding="utf-8")
    assert "layer._w8a8_grouped_fn = _bind_w8a8_grouped_kernel(" in pw_src

    for node in ast.walk(tree):
        if isinstance(node, ast.FunctionDef) and node.name == "apply_quantized":
            for inner in ast.walk(node):
                assert not isinstance(inner, ast.Try), (
                    "apply_quantized must not use try/except TypeError retry in forward"
                )
                if isinstance(inner, ast.Call) and isinstance(inner.func, ast.Name):
                    assert inner.func.id != "_w8a8_supports_batched_scales", (
                        "apply_quantized must not probe ABI at forward time"
                    )


def test_non_int8_legacy_zero_change_and_patch_header_hygiene():
    # 1. DSV4.1 attention must NOT unconditionally reject VLLM_ILU_MLA_ATTN_QUANT_TYPE.
    dsv41_attn_src = (PKG_ROOT / "models" / "deepseek_v41" / "attention.py").read_text(
        encoding="utf-8"
    )
    assert "VLLM_ILU_MLA_ATTN_QUANT_TYPE" not in dsv41_attn_src

    # 2. MiniMax index decode shares scratch without importing paged INT8 attention.
    w4a8_idx_src = (
        PKG_ROOT / "models" / "minimax_m3" / "w4a8" / "indexer.py"
    ).read_text(encoding="utf-8")
    mxfp8_idx_src = (
        PKG_ROOT / "models" / "minimax_m3" / "mxfp8" / "indexer.py"
    ).read_text(encoding="utf-8")
    common_idx_src = (PKG_ROOT / "models" / "minimax_m3" / "index_decode.py").read_text(
        encoding="utf-8"
    )
    for source in (w4a8_idx_src, mxfp8_idx_src):
        assert "from ..index_decode import decode_with_workspace" in source
        assert "paged_int8" not in source
    assert "paged_int8" not in common_idx_src

    # 3. ilu_flashmla_sparse._forward_mr_int8_kv must NOT read legacy self.use_pool4_decode.
    sparse_tree = _parse("v1/attention/backends/mla/ilu_flashmla_sparse.py")
    for node in ast.walk(sparse_tree):
        if isinstance(node, ast.FunctionDef) and node.name == "_forward_mr_int8_kv":
            for inner in ast.walk(node):
                if isinstance(inner, ast.Attribute):
                    assert inner.attr != "use_pool4_decode", (
                        "_forward_mr_int8_kv must use ilu_kv.pool4, not legacy env"
                    )

    # 4. kv_cache_utils must NOT substring-match '.compressor.'.
    kv_utils_src = (PKG_ROOT / "v1" / "core" / "kv_cache_utils.py").read_text(
        encoding="utf-8"
    )
    assert '".compressor."' not in kv_utils_src

    # 5. patch_paged_int8_config.py carries standard repo patch header fields.
    patch_hdr = (PKG_ROOT / "ilu_patch" / "patch_paged_int8_config.py").read_text(
        encoding="utf-8"
    )
    for field in ("Target", "Baseline", "Why", "How", "Scope", "Remove"):
        assert f"{field}" in patch_hdr, (
            f"patch_paged_int8_config missing header {field}"
        )


def test_retired_experimental_env_vars_absent_from_package():
    for py_file in PKG_ROOT.rglob("*.py"):
        text = py_file.read_text(encoding="utf-8")
        for env_name in _RETIRED_EXPERIMENTAL_ENVS:
            assert env_name not in text, (
                f"Retired experimental env var {env_name!r} found in "
                f"{py_file.relative_to(REPO_ROOT)}"
            )


def test_legacy_kvint8_mtp_fallback_and_static_v_scale_validation_preserved():
    runner_src = (PKG_ROOT / "v1" / "worker" / "gpu" / "model_runner.py").read_text(
        encoding="utf-8"
    )
    assert "KVINT8" in runner_src
    assert "fallback to layer_idx:%s" in runner_src

    static_quant_src = (
        PKG_ROOT / "v1" / "attention" / "ilu_static_quant.py"
    ).read_text(encoding="utf-8")
    assert "raw_num_kv_heads % num_kv_heads != 0" in static_quant_src
    assert "full.ndim != 2" in static_quant_src
