# SPDX-License-Identifier: Apache-2.0
"""CPU contract tests for the 5 INT8 KV model descriptors and draft isolation."""

from __future__ import annotations

import os
import pathlib
import pickle
import weakref
from dataclasses import dataclass, replace
from types import SimpleNamespace

import pytest

from vllm_iluvatar.config.ilu_kv import (
    apply_draft_kv_cache_policy,
    get_int8_kv_plan,
    get_target_kv_cache_context,
    refresh_target_kv_cache_context,
    resolve_draft_cache_config,
    resolve_int8_kv_plan,
    restore_int8_kv_plan_on_worker,
)
from vllm_iluvatar.models.deepseek_v41.kv_descriptor import (
    MR_INT8_DS_MLA,
    MR_INT8_DS_MLA_BYTES,
)
from vllm_iluvatar.models.glm5next.kv_descriptor import (
    MR_INT8_GLM_MLA,
    MR_INT8_GLM_MLA_BYTES,
    align_glm5next_int8_hybrid_block_size,
)
from vllm_iluvatar.models.hy_v4.kv_descriptor import (
    MR_INT8_HYV4_MLA,
    MR_INT8_HYV4_MLA_BYTES,
)
from vllm_iluvatar.models.minimax_m3.kv_descriptor import MR_INT8_MINIMAX_GQA
from vllm_iluvatar.models.step5.kv_descriptor import (
    MR_INT8_GQA_STATIC_V,
    MR_INT8_GQA_TOKENWISE_V,
    validate_step5_int8_sliding_window,
)
from vllm_iluvatar.v1.core.companion_kv import companion_planes_for_spec

REPO_ROOT = pathlib.Path(__file__).resolve().parents[2]


@dataclass
class _StubCacheConfig:
    cache_dtype: str = "int8"
    block_size: int | None = 16
    mamba_cache_dtype: str = "auto"
    mamba_ssm_cache_dtype: str = "auto"
    mamba_cache_mode: str = "align"
    mamba_block_size: int | None = 16
    mamba_page_size_padded: int | None = None
    user_specified_mamba_block_size: bool = False
    prefix_match_unit: int | None = None


def _cfg(
    arch: str,
    *,
    cache_dtype: str = "int8",
    block_size: int | None = 16,
    ilu_kv: dict | None = None,
    dp_size: int = 1,
    tp_size: int = 1,
    pp_size: int = 1,
    hisparse_config=None,
    cudagraph_mode: str | None = "NONE",
    dtype: str = "bfloat16",
    enforce_eager: bool | None = None,
    mamba_cache_dtype: str = "auto",
    mamba_ssm_cache_dtype: str = "auto",
    mamba_cache_mode: str = "align",
    speculative_config=None,
):
    return SimpleNamespace(
        model_config=SimpleNamespace(
            architectures=[arch],
            architecture=arch,
            dtype=dtype,
            enforce_eager=enforce_eager,
            hf_config=SimpleNamespace(architectures=[arch], torch_dtype=dtype),
            hf_text_config=SimpleNamespace(
                linear_num_heads=64,
                linear_head_dim=128,
                linear_conv_kernel_dim=4,
                num_hidden_layers=2,
                index_topk=2048,
                layer_types=["deepseek_sparse_attention", "sparse_attention"],
                sparse_attention_config={"sparse_attention_freq": [1, 1]},
            ),
            get_mamba_chunk_size=lambda: 64,
        ),
        cache_config=_StubCacheConfig(
            cache_dtype=cache_dtype,
            block_size=block_size,
            mamba_cache_dtype=mamba_cache_dtype,
            mamba_ssm_cache_dtype=mamba_ssm_cache_dtype,
            mamba_cache_mode=mamba_cache_mode,
            mamba_block_size=block_size,
        ),
        parallel_config=SimpleNamespace(
            data_parallel_size=dp_size,
            tensor_parallel_size=tp_size,
            pipeline_parallel_size=pp_size,
            prefill_context_parallel_size=1,
            decode_context_parallel_size=1,
        ),
        compilation_config=SimpleNamespace(cudagraph_mode=cudagraph_mode),
        attention_config=SimpleNamespace(hisparse_config=hisparse_config),
        kv_transfer_config=None,
        speculative_config=speculative_config,
        additional_config={"ilu_kv": ilu_kv} if ilu_kv is not None else None,
    )


def test_step5_descriptor_modes_and_companion_planes(monkeypatch):
    # Static V requires scale_path.
    with pytest.raises(ValueError, match="scale_path"):
        resolve_int8_kv_plan(_cfg("Step5ForCausalLM", block_size=16))

    cfg_static = _cfg(
        "Step5ForCausalLM",
        block_size=32,
        ilu_kv={"scale_mode": "static", "scale_path": "/scales/v.json"},
    )
    plan_static = resolve_int8_kv_plan(cfg_static)
    assert plan_static is not None
    assert plan_static.cache_dtype_tag == MR_INT8_GQA_STATIC_V
    assert plan_static.uses_companion_planes is True
    assert plan_static.required_l2_capabilities == ("decode_gqa_mr_int8_d192",)

    spec_static = SimpleNamespace(
        cache_dtype_str=MR_INT8_GQA_STATIC_V,
        num_kv_heads=4,
        block_size=32,
        head_size=192,
        head_size_v=192,
    )
    planes_static = companion_planes_for_spec(spec_static)
    assert [p.name for p in planes_static] == ["v_cache", "k_scale"]
    assert planes_static[0].bytes_per_block == 4 * 32 * 192
    assert planes_static[1].bytes_per_block == 4 * 32 * 4

    # Dynamic tokenwise V requires block_size=16, DP=1, eager prefill, no scale_path.
    cfg_dyn = _cfg(
        "Step5ForCausalLM",
        block_size=16,
        ilu_kv={"scale_mode": "dynamic"},
        cudagraph_mode="FULL_DECODE_ONLY",
    )
    plan_dyn = resolve_int8_kv_plan(cfg_dyn)
    assert plan_dyn is not None
    assert plan_dyn.cache_dtype_tag == MR_INT8_GQA_TOKENWISE_V
    assert plan_dyn.required_l2_capabilities == (
        "decode_gqa_mr_int8_d192",
        "decode_gqa_mr_int8_d192_tokenwise_v",
        "fmha_dense_mr_int8_tokenwise_v",
    )
    spec_dyn = SimpleNamespace(
        cache_dtype_str=MR_INT8_GQA_TOKENWISE_V,
        num_kv_heads=4,
        block_size=16,
        head_size=192,
        head_size_v=192,
    )
    planes_dyn = companion_planes_for_spec(spec_dyn)
    assert [p.name for p in planes_dyn] == ["v_cache", "k_scale", "v_scale"]

    with pytest.raises(ValueError, match="block_size == 16"):
        resolve_int8_kv_plan(
            _cfg("Step5ForCausalLM", block_size=32, ilu_kv={"scale_mode": "dynamic"})
        )
    with pytest.raises(ValueError, match="data_parallel_size == 1"):
        resolve_int8_kv_plan(
            _cfg(
                "Step5ForCausalLM",
                block_size=16,
                dp_size=2,
                ilu_kv={"scale_mode": "dynamic"},
            )
        )
    # Dynamic mode rejects FP16 early at config resolution time.
    with pytest.raises(ValueError, match="bfloat16 model dtype"):
        resolve_int8_kv_plan(
            _cfg(
                "Step5ForCausalLM",
                block_size=16,
                dtype="float16",
                ilu_kv={"scale_mode": "dynamic"},
            )
        )

    # First mode requires eager mode (rejects FULL_DECODE_ONLY, FULL, and
    # unset cudagraph_mode when enforce_eager=False).
    for bad_cg in ("FULL_DECODE_ONLY", "FULL", "PIECEWISE", "FULL_AND_PIECEWISE"):
        with pytest.raises(ValueError, match="requires eager mode"):
            resolve_int8_kv_plan(
                _cfg(
                    "Step5ForCausalLM",
                    block_size=16,
                    cudagraph_mode=bad_cg,
                    ilu_kv={"scale_mode": "first", "scale_path": "/cal"},
                )
            )
    with pytest.raises(ValueError, match="requires eager mode"):
        resolve_int8_kv_plan(
            _cfg(
                "Step5ForCausalLM",
                block_size=16,
                cudagraph_mode=None,
                enforce_eager=False,
                ilu_kv={"scale_mode": "first", "scale_path": "/cal"},
            )
        )
    plan_first_ok = resolve_int8_kv_plan(
        _cfg(
            "Step5ForCausalLM",
            block_size=16,
            cudagraph_mode="NONE",
            enforce_eager=True,
            ilu_kv={"scale_mode": "first", "scale_path": "/cal"},
        )
    )
    assert plan_first_ok is not None and plan_first_ok.scale_mode == "first"
    monkeypatch.setenv("VLLM_ILU_STEP5_SPARSE_FP8", "1")
    with pytest.raises(ValueError, match="VLLM_ILU_STEP5_SPARSE_FP8"):
        resolve_int8_kv_plan(cfg_static)


def test_glm5next_dp_online_calibration_rejection_and_pure_python_hybrid_align():
    # Default dynamic + pool4.
    cfg = _cfg("Glm5NextForCausalLM", block_size=128, tp_size=2)
    plan = resolve_int8_kv_plan(cfg)
    assert plan is not None
    assert plan.cache_dtype_tag == MR_INT8_GLM_MLA
    assert plan.state_content_bytes == MR_INT8_GLM_MLA_BYTES
    assert plan.pool4 is True
    assert plan.required_l2_capabilities == (
        "decode_sparse_mla_mr_int8",
        "decode_sparse_mla_mr_int8_pool4",
    )

    # DP>1 online calibration (first) or observe=True MUST fail fast.
    with pytest.raises(ValueError, match="data_parallel_size == 1"):
        resolve_int8_kv_plan(
            _cfg(
                "Glm5NextForCausalLM",
                dp_size=2,
                ilu_kv={"scale_mode": "first", "scale_path": "/cal"},
            )
        )
    with pytest.raises(ValueError, match="data_parallel_size == 1"):
        resolve_int8_kv_plan(
            _cfg(
                "Glm5NextForCausalLM",
                dp_size=2,
                ilu_kv={"scale_mode": "static", "scale_path": "/cal", "observe": True},
            )
        )

    # Read-only static serving on DP>1 succeeds.
    plan_dp_static = resolve_int8_kv_plan(
        _cfg(
            "Glm5NextForCausalLM",
            dp_size=4,
            ilu_kv={"scale_mode": "static", "scale_path": "/cal", "observe": False},
        )
    )
    assert plan_dp_static is not None and plan_dp_static.observe is False

    # Pure-Python hybrid aligner computes exact KDA state bytes -> aligned block_size.
    # tp=2, 64 heads -> 32 local heads, head_dim=128, conv=4, num_spec=5:
    # conv_bytes = 3*32*128*(3+5)*2 = 196,608; recurrent_bytes = 32*128*128*4 = 2,097,152
    # total state_bytes = 2,293,760. Unit = 128 * 516 = 66,048 -> ceil = 35 -> block=4480.
    cfg_hybrid = _cfg(
        "Glm5NextForCausalLM",
        block_size=64,
        tp_size=2,
        speculative_config=SimpleNamespace(
            method="mtp", num_speculative_tokens=5, kv_cache_dtype=None
        ),
    )
    plan_hybrid = resolve_int8_kv_plan(cfg_hybrid)
    assert plan_hybrid is not None
    align_glm5next_int8_hybrid_block_size(
        cfg_hybrid, plan_hybrid, indexer_alignment=128
    )
    assert cfg_hybrid.cache_config.block_size == 4480
    assert cfg_hybrid.cache_config.mamba_block_size == 4480
    assert (
        cfg_hybrid.cache_config.mamba_page_size_padded == 4480 * MR_INT8_GLM_MLA_BYTES
    )


def test_deepseek_v41_and_minimax_m3_descriptors(monkeypatch):
    cfg_ds = _cfg("DeepseekV41ForCausalLM", block_size=64)
    plan_ds = resolve_int8_kv_plan(cfg_ds)
    assert plan_ds is not None
    assert plan_ds.cache_dtype_tag == MR_INT8_DS_MLA
    assert plan_ds.state_content_bytes == MR_INT8_DS_MLA_BYTES
    assert plan_ds.kv_layout == "BLNHC"
    assert plan_ds.pp_circular_split_enabled is True
    assert plan_ds.circular_split_role == "compressor_ring"

    monkeypatch.setenv("VLLM_ILU_DS41_MAIN_KV_FORMAT", "int8_affine")
    with pytest.raises(ValueError, match="VLLM_ILU_DS41_MAIN_KV_FORMAT"):
        resolve_int8_kv_plan(cfg_ds)
    monkeypatch.delenv("VLLM_ILU_DS41_MAIN_KV_FORMAT")

    # MiniMax requires static scale_path and block_size=128.
    with pytest.raises(ValueError, match="scale_path"):
        resolve_int8_kv_plan(_cfg("IluMiniMaxM3SparseForCausalLM", block_size=128))
    with pytest.raises(ValueError, match="scale_mode='static'"):
        resolve_int8_kv_plan(
            _cfg(
                "IluMiniMaxM3SparseForCausalLM",
                block_size=128,
                ilu_kv={"scale_mode": "dynamic"},
            )
        )
    with pytest.raises(ValueError, match="block_size == 128"):
        resolve_int8_kv_plan(
            _cfg(
                "IluMiniMaxM3SparseForCausalLM",
                block_size=64,
                ilu_kv={"scale_mode": "static", "scale_path": "/scales"},
            )
        )
    plan_mm = resolve_int8_kv_plan(
        _cfg(
            "IluMiniMaxM3SparseForCausalLM",
            block_size=128,
            ilu_kv={"scale_mode": "static", "scale_path": "/scales"},
        )
    )
    assert plan_mm is not None
    assert plan_mm.cache_dtype_tag == MR_INT8_MINIMAX_GQA
    assert plan_mm.required_l2_capabilities == ("decode_gqa",)


def test_hyv4_hisparse_rejected_at_plan_and_construction_sites():
    cfg_ok = _cfg("HYV4ForCausalLM", block_size=64)
    plan = resolve_int8_kv_plan(cfg_ok)
    assert plan is not None
    assert plan.cache_dtype_tag == MR_INT8_HYV4_MLA
    assert plan.state_content_bytes == MR_INT8_HYV4_MLA_BYTES

    cfg_hisparse = _cfg(
        "HYV4ForCausalLM",
        block_size=64,
        hisparse_config=SimpleNamespace(enabled=True),
    )
    with pytest.raises(ValueError, match="HYV4 INT8 KV does not support HiSparse"):
        resolve_int8_kv_plan(cfg_hisparse)

    # Verify construct-time and runtime HiSparse rejection guards exist in HYV4 modules.
    attn_src = (
        REPO_ROOT / "vllm_iluvatar" / "models" / "hy_v4" / "attention.py"
    ).read_text(encoding="utf-8")
    sparse_src = (
        REPO_ROOT / "vllm_iluvatar" / "models" / "hy_v4" / "flashmla_sparse.py"
    ).read_text(encoding="utf-8")
    assert "HYV4 INT8 KV does not support HiSparse" in attn_src
    assert "HYV4 INT8 KV does not support HiSparse" in sparse_src


@pytest.mark.parametrize("arch", ["HYV4ForCausalLM", "HYV4VLForConditionalGeneration"])
def test_hyv4_rejects_mixed_full_attention_layers(arch):
    cfg = _cfg(arch, block_size=64)
    cfg.model_config.hf_text_config.layer_types[0] = "full_attention"
    with pytest.raises(ValueError, match="all target layers.*sparse attention"):
        resolve_int8_kv_plan(cfg)


def test_glm5next_shared_mtp_uses_final_kda_block_size():
    spec = SimpleNamespace(method="mtp", kv_cache_dtype=None, num_speculative_tokens=5)
    cfg = _cfg("Glm5NextForCausalLM", block_size=64, tp_size=2, speculative_config=spec)
    plan = resolve_int8_kv_plan(cfg)
    assert apply_draft_kv_cache_policy(cfg, plan) == "int8"
    assert get_target_kv_cache_context(cfg).block_size == 64

    align_glm5next_int8_hybrid_block_size(cfg, plan, indexer_alignment=128)
    refresh_target_kv_cache_context(cfg)
    target = get_target_kv_cache_context(cfg)
    assert target.block_size == cfg.cache_config.block_size == 4480
    assert target.kv_plan is plan

    # vLLM replaces CacheConfig for the draft dtype, inheriting the target's
    # final block_size without inheriting side-table metadata.
    draft = replace(cfg.cache_config, cache_dtype=spec.kv_cache_dtype)
    resolved = resolve_draft_cache_config(target, draft, role="shared_cache")
    assert resolved.block_size == 4480 and get_int8_kv_plan(resolved) is plan
    with pytest.raises(ValueError, match="block_size mismatch"):
        resolve_draft_cache_config(
            target, replace(draft, block_size=64), role="shared_cache"
        )


def test_resolve_draft_cache_config_independent_vs_shared_cache():
    target_cfg = _cfg(
        "IluMiniMaxM3SparseForCausalLM",
        block_size=128,
        ilu_kv={"scale_mode": "static", "scale_path": "/scales"},
    )
    target_plan = resolve_int8_kv_plan(target_cfg)
    assert target_plan is not None

    # Independent role: inherited 'int8' is isolated to 'auto' without mutating target.
    resolved_ind = resolve_draft_cache_config(
        target_cfg, target_cfg.cache_config, role="independent"
    )
    assert resolved_ind is not target_cfg.cache_config
    assert resolved_ind.cache_dtype == "auto"
    assert get_int8_kv_plan(resolved_ind) is None
    assert target_cfg.cache_config.cache_dtype == "int8"
    assert get_int8_kv_plan(target_cfg) is target_plan

    # Independent role rejects explicit 'int8' consistently with policy.
    explicit_int8_draft = _StubCacheConfig(cache_dtype="int8", block_size=128)
    with pytest.raises(ValueError, match="Independent draft does not support explicit"):
        resolve_draft_cache_config(target_cfg, explicit_int8_draft, role="independent")

    # Independent role preserves explicit unquantized draft dtype (e.g. bfloat16).
    explicit_draft = _StubCacheConfig(cache_dtype="bfloat16", block_size=16)
    assert (
        resolve_draft_cache_config(target_cfg, explicit_draft, role="independent")
        is explicit_draft
    )

    # Shared-cache role: dataclasses.replace has no side-table plan; policy
    # verifies compatibility and re-attaches target_plan cleanly.
    step5_cfg = _cfg(
        "Step5ForCausalLM",
        block_size=16,
        ilu_kv={"scale_mode": "static", "scale_path": "/scales.json"},
    )
    step5_plan = resolve_int8_kv_plan(step5_cfg)
    assert step5_plan is not None
    replaced = replace(step5_cfg.cache_config, cache_dtype="int8")
    assert get_int8_kv_plan(replaced) is None
    checked_calls: list[object] = []
    resolved_shared = resolve_draft_cache_config(
        step5_cfg,
        replaced,
        role="shared_cache",
        shared_spec_check=lambda p, dc: checked_calls.append((p, dc)),
    )
    assert get_int8_kv_plan(resolved_shared) is step5_plan
    assert len(checked_calls) == 1

    # Shared-cache mismatch fails fast.
    bad_bs = replace(step5_cfg.cache_config, block_size=32)
    with pytest.raises(ValueError, match="block_size mismatch"):
        resolve_draft_cache_config(step5_cfg, bad_bs, role="shared_cache")
    bad_dtype = replace(step5_cfg.cache_config, cache_dtype="bfloat16")
    with pytest.raises(ValueError, match="dtype mismatch"):
        resolve_draft_cache_config(step5_cfg, bad_dtype, role="shared_cache")


def test_apply_draft_kv_cache_policy_via_native_speculative_config():
    # DSpark independent draft gets kv_cache_dtype="auto" when unset.
    spec_dspark = SimpleNamespace(
        method="dspark",
        kv_cache_dtype=None,
        draft_model_config=SimpleNamespace(
            architectures=["IluMiniMaxDSparkForCausalLM"]
        ),
    )
    cfg_mm = _cfg(
        "IluMiniMaxM3SparseForCausalLM",
        block_size=128,
        ilu_kv={"scale_mode": "static", "scale_path": "/scales"},
        speculative_config=spec_dspark,
    )
    plan_mm = resolve_int8_kv_plan(cfg_mm)
    assert apply_draft_kv_cache_policy(cfg_mm, plan_mm) == "auto"
    assert spec_dspark.kv_cache_dtype == "auto"

    # Explicit 'int8' on ANY independent draft fails fast (even if draft arch
    # happens to match a registered INT8 target architecture).
    for draft_arch in ("Qwen3DSparkForCausalLM", "HYV4ForCausalLM"):
        spec_bad = SimpleNamespace(
            method="dspark",
            kv_cache_dtype="int8",
            draft_model_config=SimpleNamespace(architectures=[draft_arch]),
        )
        cfg_mm_bad = _cfg(
            "IluMiniMaxM3SparseForCausalLM",
            block_size=128,
            ilu_kv={"scale_mode": "static", "scale_path": "/scales"},
            speculative_config=spec_bad,
        )
        with pytest.raises(ValueError, match="Independent draft"):
            apply_draft_kv_cache_policy(cfg_mm_bad, resolve_int8_kv_plan(cfg_mm_bad))

    # Same-family shared-cache MTP on GLM-5.3 defaults to 'int8' (matching target),
    # stamps real target context, and rejects explicit mismatched dtypes.
    spec_mtp = SimpleNamespace(
        method="mtp",
        kv_cache_dtype=None,
        draft_model_config=SimpleNamespace(architectures=["Glm5NextMTPModel"]),
    )
    cfg_glm = _cfg("Glm5NextForCausalLM", block_size=64, speculative_config=spec_mtp)
    glm_plan = resolve_int8_kv_plan(cfg_glm)
    assert apply_draft_kv_cache_policy(cfg_glm, glm_plan) == "int8"
    assert spec_mtp.kv_cache_dtype == "int8"

    # Simulate vLLM apply_draft_overrides (dataclasses.replace has no side-table plan):
    # passing get_target_kv_cache_context(draft_vllm_cfg) compares REAL target vs draft.
    draft_vllm_cfg = SimpleNamespace(
        cache_config=replace(cfg_glm.cache_config, cache_dtype="int8"),
        speculative_config=spec_mtp,
    )
    resolved_mtp_cache = resolve_draft_cache_config(
        get_target_kv_cache_context(draft_vllm_cfg),
        draft_vllm_cfg.cache_config,
        role="shared_cache",
    )
    assert get_int8_kv_plan(resolved_mtp_cache) is glm_plan

    # If draft cache diverges from the REAL target (e.g., bfloat16 or wrong block_size),
    # get_target_kv_cache_context catches the mismatch cleanly.
    bad_draft_vllm_cfg = SimpleNamespace(
        cache_config=replace(cfg_glm.cache_config, cache_dtype="bfloat16"),
        speculative_config=spec_mtp,
    )
    with pytest.raises(ValueError, match="dtype mismatch"):
        resolve_draft_cache_config(
            get_target_kv_cache_context(bad_draft_vllm_cfg),
            bad_draft_vllm_cfg.cache_config,
            role="shared_cache",
        )

    # Explicit mismatched kv_cache_dtype on shared-cache MTP fails at policy time.
    spec_mtp_mismatch = SimpleNamespace(
        method="mtp",
        kv_cache_dtype="bfloat16",
        draft_model_config=SimpleNamespace(architectures=["Glm5NextMTPModel"]),
    )
    cfg_glm_bad = _cfg(
        "Glm5NextForCausalLM", block_size=64, speculative_config=spec_mtp_mismatch
    )
    with pytest.raises(ValueError, match="Shared-cache MTP draft"):
        apply_draft_kv_cache_policy(cfg_glm_bad, resolve_int8_kv_plan(cfg_glm_bad))


def test_step5_first_calibration_restarts_with_static_v_scale(tmp_path):
    torch = pytest.importorskip("torch")
    from vllm_iluvatar.models.step5.v_scale import Step5FirstVScale, load_static_v_scale
    from vllm_iluvatar.v1.attention.paged_int8 import write_scale_record

    (tmp_path / "calibrate").touch()
    values = torch.tensor([[[127.0, -254.0]], [[4096.0, 4096.0]]])
    slots = torch.tensor([0, -1])
    for rank in (0, 1):
        first = Step5FirstVScale(tmp_path, rank, "2")
        scales = torch.ones((1, 2), dtype=torch.float32)
        first.prepare(
            values * (rank + 1),
            slots,
            scales,
            slot_limit=8,
            num_prefills=1,
            num_decode_tokens=0,
        )
        assert first.record.read_text(encoding="utf-8").endswith("\n")
        loaded = load_static_v_scale(tmp_path, tp_rank=rank, layer_id="2", shape=(1, 2))
        torch.testing.assert_close(loaded, scales, rtol=0, atol=0)

    explicit_mtp = tmp_path / "tp1" / "mtp.0.json"
    write_scale_record(explicit_mtp, {"v_scale": [[3.0, 4.0]]})
    mtp = load_static_v_scale(tmp_path, tp_rank=1, layer_id="mtp.0", shape=(1, 2))
    torch.testing.assert_close(mtp, torch.tensor([[3.0, 4.0]]), rtol=0, atol=0)
    fallback = load_static_v_scale(tmp_path, tp_rank=0, layer_id="mtp.0", shape=(1, 2))
    torch.testing.assert_close(fallback, torch.tensor([[1.0, 2.0]]), rtol=0, atol=0)
    write_scale_record(explicit_mtp, {"v_scale": [[0.0, 4.0]]})
    with pytest.raises(ValueError, match="finite and positive"):
        load_static_v_scale(tmp_path, tp_rank=1, layer_id="mtp.0", shape=(1, 2))


def test_glm_first_scale_keeps_device_value_on_publish_failure(tmp_path, monkeypatch):
    torch = pytest.importorskip("torch")
    from vllm_iluvatar.models.glm5next import int8_scale

    (tmp_path / "calibrate").touch()
    scale = int8_scale.GlmInt8Scale("first", tmp_path, "layer0", 0, torch.device("cpu"))

    def fail_write(*_args):
        raise OSError("failed to publish calibration")

    rows, slots = torch.full((1, 2), 254.0), torch.zeros(1, dtype=torch.int32)
    with monkeypatch.context() as patch:
        patch.setattr(int8_scale, "write_scale_record", fail_write)
        with pytest.raises(OSError, match="failed to publish"):
            scale.prepare_prefill(rows, slots)
    assert (
        not scale.record.exists() and not scale.calibrated and scale.value.item() == 0.0
    )
    scale.prepare_prefill(rows, slots)
    loaded = int8_scale.GlmInt8Scale(
        "static", tmp_path, "layer0", 0, torch.device("cpu")
    )
    assert scale.calibrated and loaded.value.item() == scale.value.item() == 2.0


@pytest.mark.parametrize("frequencies", [None, [1], [0, 1], [1, 0]])
def test_minimax_int8_rejects_missing_or_ordinary_attention_layers(frequencies):
    cfg = _cfg(
        "IluMiniMaxM3SparseForCausalLM",
        block_size=128,
        ilu_kv={"scale_mode": "static", "scale_path": "/scales"},
    )
    cfg.model_config.hf_text_config.sparse_attention_config = {
        "sparse_attention_freq": frequencies
    }
    with pytest.raises(ValueError, match="nonzero sparse_attention_freq"):
        resolve_int8_kv_plan(cfg)


@pytest.mark.parametrize("value", [1e50, 1e-50])
def test_glm_static_scale_must_be_positive_finite_float32(tmp_path, value):
    import json

    import torch

    from vllm_iluvatar.models.glm5next.int8_scale import GlmInt8Scale

    shard = tmp_path / "tp0"
    shard.mkdir()
    (shard / "layer0.json").write_text(json.dumps({"scale": value}), encoding="utf-8")
    with pytest.raises(ValueError, match="Invalid GLM INT8 cache scale"):
        GlmInt8Scale("static", tmp_path, "layer0", 0, torch.device("cpu"))


def test_minimax_dspark_replace_and_worker_pickle_restore():
    pytest.importorskip("vllm")
    from vllm.config import CacheConfig, SpeculativeConfig, VllmConfig
    from vllm.config import cache as cache_module
    from vllm.config import utils as config_utils

    from vllm_iluvatar.ilu_patch.patch_paged_int8_config import (
        _add_paged_int8_cache_dtype,
    )

    _add_paged_int8_cache_dtype(cache_module)
    # Construct the real dataclasses without loading models or initializing a platform.
    spec = object.__new__(SpeculativeConfig)
    spec.method = "dspark"
    spec.kv_cache_dtype = None
    spec.num_speculative_tokens = 5
    spec.draft_model_config = SimpleNamespace(
        architectures=["IluMiniMaxDSparkForCausalLM"]
    )
    seed = _cfg(
        "IluMiniMaxM3SparseForCausalLM",
        block_size=128,
        tp_size=16,
        ilu_kv={"scale_mode": "static", "scale_path": "/scales"},
        speculative_config=spec,
    )
    del seed.model_config.get_mamba_chunk_size  # The fixture has a local lambda.
    vllm_config = object.__new__(VllmConfig)
    vars(vllm_config).update(vars(seed))
    vllm_config.cache_config = CacheConfig(cache_dtype="int8", block_size=128)
    cache = vllm_config.cache_config
    cache_keys, spec_keys = set(vars(cache)), set(vars(spec))

    plan = resolve_int8_kv_plan(vllm_config)
    assert plan is not None
    assert apply_draft_kv_cache_policy(vllm_config, plan) == "auto"
    assert set(vars(cache)) == cache_keys and set(vars(spec)) == spec_keys
    assert not any(key.startswith("_ilu_") for key in vars(cache) | vars(spec))
    assert get_int8_kv_plan(cache) is plan

    draft = config_utils.replace(cache, cache_dtype=spec.kv_cache_dtype)
    assert draft.cache_dtype == "auto"
    assert draft.block_size == 128
    assert get_int8_kv_plan(draft) is None
    assert "_ilu_kv_plan" not in vars(draft)

    worker_config = pickle.loads(pickle.dumps(vllm_config))
    worker_cache = worker_config.cache_config
    assert get_int8_kv_plan(worker_cache) is None
    assert get_target_kv_cache_context(worker_config).kv_plan is None
    # This is the pre-model-load step used by both IluWorker entry points.
    restored = restore_int8_kv_plan_on_worker(worker_config)
    assert restored == plan and get_int8_kv_plan(worker_cache) is restored
    assert restore_int8_kv_plan_on_worker(worker_config) is restored
    assert get_target_kv_cache_context(worker_config).kv_plan is restored
    assert set(vars(worker_cache)) == cache_keys
    assert set(vars(worker_config.speculative_config)) == spec_keys
    worker_draft = config_utils.replace(
        worker_cache, cache_dtype=worker_config.speculative_config.kv_cache_dtype
    )
    assert worker_draft.cache_dtype == "auto"
    assert get_int8_kv_plan(worker_draft) is None
    assert get_int8_kv_plan(worker_cache) is restored

    legacy = CacheConfig(cache_dtype="auto", block_size=128)
    legacy._ilu_glm5next_fp8_kv = True
    new_cache = config_utils.replace(legacy, block_size=64)
    assert new_cache.block_size == 64
    assert legacy._ilu_glm5next_fp8_kv is True
    assert "_ilu_glm5next_fp8_kv" not in vars(new_cache)


def test_plan_side_table_releases_weakrefable_configs():
    from vllm_iluvatar.config.ilu_kv import _CACHE_PLANS, _TARGET_CONTEXTS

    @dataclass
    class Spec:
        method: str = "dspark"
        kv_cache_dtype: str | None = None

    cfg = _cfg(
        "IluMiniMaxM3SparseForCausalLM",
        block_size=128,
        ilu_kv={"scale_path": "/scales"},
        speculative_config=Spec(),
    )
    apply_draft_kv_cache_policy(cfg, resolve_int8_kv_plan(cfg))
    cache, spec = cfg.cache_config, cfg.speculative_config
    assert _CACHE_PLANS.get(cache) is not None
    assert _TARGET_CONTEXTS.get(spec) is not None
    cache_ref, spec_ref = weakref.ref(cache), weakref.ref(spec)
    cache_id, spec_id = id(cache), id(spec)
    del cache, spec, cfg
    assert cache_ref() is None and spec_ref() is None
    assert cache_id not in _CACHE_PLANS._entries
    assert spec_id not in _TARGET_CONTEXTS._entries


@pytest.fixture
def _cpu_int8_vllm(monkeypatch):
    pytest.importorskip("vllm")
    import vllm.platforms
    from vllm.config import cache as cache_module
    from vllm.platforms.cpu import CpuPlatform

    from vllm_iluvatar.ilu_patch.patch_paged_int8_config import (
        _add_paged_int8_cache_dtype,
    )

    class ConfigOnlyPlatform(CpuPlatform):
        @classmethod
        def check_and_update_config(cls, cfg):
            # Exercise the production INT8 validation in VllmConfig post-init.
            # No device capabilities or allocator are needed for config tests.
            apply_draft_kv_cache_policy(cfg, resolve_int8_kv_plan(cfg))

    _add_paged_int8_cache_dtype(cache_module)
    monkeypatch.setattr(vllm.platforms, "_current_platform", ConfigOnlyPlatform())


def test_real_vllm_replace_discards_only_inherited_target_int8_options(
    _cpu_int8_vllm, tmp_path
):
    from transformers import LlamaConfig
    from vllm.config import CacheConfig, DeviceConfig, ModelConfig, VllmConfig
    from vllm.config import utils as conf

    cfg = VllmConfig(device_config=DeviceConfig(device="cpu"))
    cfg.cache_config = CacheConfig(cache_dtype="int8", block_size=128)
    extra = {"ilu_kv": {"scale_path": "/calibrated/minimax"}, "other": {"keep": True}}
    cfg.additional_config = extra
    cfg.model_config = _cfg("IluMiniMaxM3SparseForCausalLM").model_config
    plan = resolve_int8_kv_plan(cfg)
    assert plan is not None

    draft_cache = conf.replace(cfg.cache_config, cache_dtype="auto")
    # Use a real draft ModelConfig so upstream validates the replacement
    # through VllmConfig post-init without importing or loading weights.
    LlamaConfig(
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=1,
        num_attention_heads=4,
        num_key_value_heads=4,
    ).save_pretrained(tmp_path)
    draft_model = ModelConfig(
        model=str(tmp_path),
        skip_tokenizer_init=True,
        enforce_eager=True,
        max_model_len=128,
    )
    draft = conf.replace(cfg, cache_config=draft_cache, model_config=draft_model)
    assert draft.cache_config.cache_dtype == "auto"
    assert draft.additional_config == {"other": {"keep": True}}
    assert draft.additional_config is not extra
    assert draft.additional_config["other"] is extra["other"]
    assert cfg.additional_config is extra
    assert cfg.additional_config["ilu_kv"]["scale_path"] == plan.scale_path
    assert get_int8_kv_plan(cfg.cache_config) is plan
    assert get_int8_kv_plan(draft.cache_config) is None
    assert (
        resolve_draft_cache_config(cfg, draft.cache_config, role="independent")
        is draft_cache
    )

    with pytest.raises(ValueError, match="additional_config.ilu_kv requires"):
        conf.replace(
            cfg,
            cache_config=draft_cache,
            model_config=draft_model,
            additional_config=extra,
        )
    with pytest.raises(ValueError, match="additional_config.ilu_kv requires"):
        VllmConfig(
            model_config=draft_model,
            cache_config=draft_cache,
            device_config=DeviceConfig(device="cpu"),
            additional_config=extra,
        )


@pytest.mark.parametrize("mode", ["dynamic", "static"])
def test_step5_mtp3_tp4_pp4_real_checkpoint_config(_cpu_int8_vllm, mode):
    from vllm.config import (
        CacheConfig,
        DeviceConfig,
        ModelConfig,
        ParallelConfig,
        SpeculativeConfig,
        VllmConfig,
    )
    from vllm.model_executor.models import ModelRegistry
    from vllm.v1.spec_decode.step3p5 import Step3p5MTPProposer

    from vllm_iluvatar.ilu_patch.general_patches.models.patch_speculative_config import (
        register as register_spec_config,
    )
    from vllm_iluvatar.models.step5 import config as _step5_config  # noqa: F401
    from vllm_iluvatar.models.step5.mtp import draft_decoder_config
    from vllm_iluvatar.v1.spec_decode.step3p5 import make_create_draft_vllm_config

    model_dir = os.environ.get("ILU_STEP5_TEST_MODEL")
    if not model_dir:
        pytest.skip("set ILU_STEP5_TEST_MODEL to the Step-5 W4A8 checkpoint")
    assert pathlib.Path(model_dir, "config.json").is_file()
    ModelRegistry.register_model(
        "Step5ForCausalLM", "vllm_iluvatar.models.step5.model:Step5ForCausalLM"
    )
    ModelRegistry.register_model("Step5MTP", "vllm_iluvatar.models.step5.mtp:Step5MTP")
    register_spec_config()
    model = ModelConfig(
        model=model_dir,
        skip_tokenizer_init=True,
        dtype="bfloat16",
        enforce_eager=True,
        max_model_len=2048,
    )
    options = {"scale_mode": mode}
    if mode == "static":
        options["scale_path"] = "/calibrated/step5"
    pc = ParallelConfig(
        tensor_parallel_size=4,
        pipeline_parallel_size=4,
        distributed_executor_backend="external_launcher",
    )
    spec = SpeculativeConfig(
        method="mtp",
        num_speculative_tokens=3,
        target_model_config=model,
        target_parallel_config=pc,
    )
    cfg = VllmConfig(
        model_config=model,
        parallel_config=pc,
        speculative_config=spec,
        device_config=DeviceConfig(device="cpu"),
        cache_config=CacheConfig(cache_dtype="int8", block_size=16),
        additional_config={"ilu_kv": options},
    )
    plan = get_int8_kv_plan(cfg)
    assert plan is not None and plan.scale_mode == mode
    assert spec.kv_cache_dtype == "int8" and spec.num_speculative_tokens == 3
    assert spec.draft_model_config.architecture == "Step5MTP"
    proposer = Step3p5MTPProposer.__new__(Step3p5MTPProposer)
    proposer.vllm_config = cfg
    proposer.speculative_config = spec
    proposer.draft_model_config = spec.draft_model_config
    orig = Step3p5MTPProposer._create_draft_vllm_config
    # Plugin activation may already have installed this wrapper in the CPU image.
    create = make_create_draft_vllm_config(getattr(orig, "__wrapped__", orig))
    draft = create(proposer)
    draft_plan = get_int8_kv_plan(draft)
    assert draft.model_config is spec.draft_model_config
    assert draft.parallel_config.pipeline_parallel_size == 1
    assert draft.parallel_config.tensor_parallel_size == 4
    assert (
        proposer.vllm_config is cfg and cfg.parallel_config.pipeline_parallel_size == 4
    )
    assert draft.cache_config.cache_dtype == "int8"
    assert draft_plan is not None and draft_plan.fingerprint == plan.fingerprint
    assert draft.additional_config["ilu_kv"] == options
    layer_cfg = draft_decoder_config(draft)
    assert get_int8_kv_plan(layer_cfg).fingerprint == plan.fingerprint
    assert get_target_kv_cache_context(draft).kv_plan.fingerprint == plan.fingerprint

    from vllm.v1.core.kv_cache_utils import (
        get_kv_cache_configs,
        get_kv_cache_groups,
        is_kv_cache_spec_uniform,
    )

    from vllm_iluvatar.models.step5.int8_attention import _step5_int8_cache_spec
    from vllm_iluvatar.v1.core.companion_kv_specs import (
        CompanionFullAttentionSpec,
        CompanionSlidingWindowSpec,
        CompanionSpecMergeError,
    )

    cfg.scheduler_config.disable_hybrid_kv_cache_manager = False
    cfg.cache_config.kv_cache_layout = plan.kv_layout
    full = _step5_int8_cache_spec(
        SimpleNamespace(
            _step5_int8_plan=plan,
            num_kv_heads=2,
            sliding_window=None,
        ),
        cfg,
    )
    swa = _step5_int8_cache_spec(
        SimpleNamespace(
            _step5_int8_plan=plan,
            num_kv_heads=2,
            sliding_window=512,
        ),
        cfg,
    )
    assert isinstance(full, CompanionFullAttentionSpec)
    assert isinstance(swa, CompanionSlidingWindowSpec)
    assert issubclass(CompanionSpecMergeError, ValueError)
    for left, right in ((full, swa), (swa, full)):
        with pytest.raises(CompanionSpecMergeError):
            type(left).merge([left, right])
        assert not is_kv_cache_spec_uniform({"a": left, "b": right})

    # One representative TP rank per PP stage, including the three MTP layers.
    workers = [
        {
            f"model.layers.{23 * rank}.self_attn.attn": full,
            f"model.layers.{23 * rank + 1}.self_attn.attn": swa,
        }
        for rank in range(4)
    ]
    mtp_start = model.hf_config.num_hidden_layers
    workers[-1].update(
        {f"model.layers.{mtp_start + i}.self_attn.attn": swa for i in range(3)}
    )
    mixed = {name: cache for worker in workers for name, cache in worker.items()}
    groups = get_kv_cache_groups(cfg, mixed)
    assert len(groups) > 1
    assert {name for group in groups for name in group.layer_names} == set(mixed)
    configs = get_kv_cache_configs(cfg, workers, [64 << 20] * 4)
    assert len(configs) == 4 and all(config.num_blocks > 0 for config in configs)
    assert len({config.num_blocks for config in configs}) == 1
    for config, worker in zip(configs, workers):
        assert {
            name for group in config.kv_cache_groups for name in group.layer_names
        } == set(worker)
        for group in config.kv_cache_groups:
            assert group.kv_cache_spec.cache_dtype_str == plan.cache_dtype_tag


def test_glm5next_compute_mode_options_and_capabilities():
    # Default (auto) preserves legacy required_l2_capabilities for backwards compatibility.
    cfg_auto = _cfg("Glm5NextForCausalLM", block_size=64)
    plan_auto = resolve_int8_kv_plan(cfg_auto)
    assert plan_auto is not None
    assert plan_auto.option("compute_mode", "auto") == "auto"
    assert plan_auto.required_l2_capabilities == (
        "decode_sparse_mla_mr_int8",
        "decode_sparse_mla_mr_int8_pool4",
    )

    # Explicit s8_mma requires the s8 MMA L2 capability.
    cfg_s8 = _cfg(
        "Glm5NextForCausalLM", block_size=64, ilu_kv={"compute_mode": "s8_mma"}
    )
    plan_s8 = resolve_int8_kv_plan(cfg_s8)
    assert plan_s8 is not None
    assert plan_s8.option("compute_mode") == "s8_mma"
    assert plan_s8.required_l2_capabilities == (
        "decode_sparse_mla_mr_int8",
        "decode_sparse_mla_mr_int8_pool4",
        "decode_sparse_mla_mr_int8_s8_mma",
    )

    # Explicit mode_a stays compatible without s8_mma capability.
    cfg_mode_a = _cfg(
        "Glm5NextForCausalLM",
        block_size=64,
        ilu_kv={"compute_mode": "mode_a", "pool4": False},
    )
    plan_mode_a = resolve_int8_kv_plan(cfg_mode_a)
    assert plan_mode_a is not None
    assert plan_mode_a.option("compute_mode") == "mode_a"
    assert plan_mode_a.required_l2_capabilities == ("decode_sparse_mla_mr_int8",)

    # Invalid compute_mode is rejected loudly.
    cfg_bad = _cfg("Glm5NextForCausalLM", block_size=64, ilu_kv={"compute_mode": "fp4"})
    with pytest.raises(ValueError, match="compute_mode"):
        resolve_int8_kv_plan(cfg_bad)


def test_deepseek_v41_compute_mode_options_and_hyv4_mode_a_isolation():
    # DeepSeek-V4.1 default (auto) preserves legacy required_l2_capabilities and
    # defaults to s8_mma at runtime when L2 capability is present.
    cfg_auto = _cfg("IluDeepseekV41ForCausalLM", block_size=16)
    plan_auto = resolve_int8_kv_plan(cfg_auto)
    assert plan_auto is not None
    assert plan_auto.option("compute_mode", "auto") == "auto"
    assert plan_auto.required_l2_capabilities == ("decode_sparse_mla_mr_int8",)

    # Explicit s8_mma requires decode_sparse_mla_mr_int8_s8_mma capability.
    cfg_s8 = _cfg(
        "IluDeepseekV41ForCausalLM",
        block_size=16,
        ilu_kv={"compute_mode": "s8_mma"},
    )
    plan_s8 = resolve_int8_kv_plan(cfg_s8)
    assert plan_s8 is not None
    assert plan_s8.option("compute_mode") == "s8_mma"
    assert plan_s8.required_l2_capabilities == (
        "decode_sparse_mla_mr_int8",
        "decode_sparse_mla_mr_int8_s8_mma",
    )

    # Explicit mode_a allows switching back to Mode A without s8_mma capability.
    cfg_mode_a = _cfg(
        "IluDeepseekV41ForCausalLM",
        block_size=16,
        ilu_kv={"compute_mode": "mode_a"},
    )
    plan_mode_a = resolve_int8_kv_plan(cfg_mode_a)
    assert plan_mode_a is not None
    assert plan_mode_a.option("compute_mode") == "mode_a"
    assert plan_mode_a.required_l2_capabilities == ("decode_sparse_mla_mr_int8",)

    # Invalid compute_mode is rejected loudly.
    cfg_bad = _cfg(
        "IluDeepseekV41ForCausalLM",
        block_size=16,
        ilu_kv={"compute_mode": "fp4"},
    )
    with pytest.raises(ValueError, match="compute_mode"):
        resolve_int8_kv_plan(cfg_bad)

    # HYV4 (640B) stays on Mode A and explicitly rejects compute_mode='s8_mma'.
    cfg_hyv4_default = _cfg("HYV4ForCausalLM", block_size=16)
    plan_hyv4 = resolve_int8_kv_plan(cfg_hyv4_default)
    assert plan_hyv4 is not None
    assert plan_hyv4.cache_dtype_tag == MR_INT8_HYV4_MLA
    assert plan_hyv4.required_l2_capabilities == ("decode_sparse_mla_mr_int8",)
    cfg_hyv4_s8 = _cfg(
        "HYV4ForCausalLM",
        block_size=16,
        ilu_kv={"compute_mode": "s8_mma"},
    )
    with pytest.raises(ValueError, match="compute_mode"):
        resolve_int8_kv_plan(cfg_hyv4_s8)


def test_step5_sliding_window_validation_fail_fast():
    assert validate_step5_int8_sliding_window(None) is None
    assert validate_step5_int8_sliding_window(-1) == (-1, -1)
    assert validate_step5_int8_sliding_window((-1, -1)) == (-1, -1)
    assert validate_step5_int8_sliding_window(512) == (511, 0)
    assert validate_step5_int8_sliding_window((511, 0)) == (511, 0)
    assert validate_step5_int8_sliding_window([511, 0]) == (511, 0)

    for bad_sw in (256, 1024, (255, 0), (1023, 0), (511, 1), 0, True):
        with pytest.raises(ValueError, match="sliding_window=512"):
            validate_step5_int8_sliding_window(bad_sw)

    # Plan resolution rejects unsupported sliding_window when sliding layers exist
    # or when layer_types is omitted.
    for layer_types in (["sliding_attention", "full_attention"], None):
        cfg_bad = _cfg(
            "Step5ForCausalLM",
            block_size=16,
            ilu_kv={"scale_mode": "dynamic"},
        )
        cfg_bad.model_config.hf_text_config.sliding_window = 1024
        cfg_bad.model_config.hf_text_config.layer_types = layer_types
        with pytest.raises(ValueError, match="sliding_window=512"):
            resolve_int8_kv_plan(cfg_bad)

    # sliding_window=512 is accepted.
    cfg_ok = _cfg(
        "Step5ForCausalLM",
        block_size=16,
        ilu_kv={"scale_mode": "dynamic"},
    )
    cfg_ok.model_config.hf_text_config.sliding_window = 512
    cfg_ok.model_config.hf_text_config.layer_types = [
        "sliding_attention",
        "full_attention",
    ]
    assert resolve_int8_kv_plan(cfg_ok) is not None

    # Full-attention-only models are allowed even if an unused sliding_window
    # attribute is present on hf_text_config.
    cfg_full = _cfg(
        "Step5ForCausalLM",
        block_size=16,
        ilu_kv={"scale_mode": "dynamic"},
    )
    cfg_full.model_config.hf_text_config.sliding_window = 1024
    cfg_full.model_config.hf_text_config.layer_types = ["full_attention"]
    assert resolve_int8_kv_plan(cfg_full) is not None


def test_step5_int8_attention_rejects_unsupported_sliding_window():
    pytest.importorskip("torch")
    pytest.importorskip("vllm")
    from vllm_iluvatar.models.step5.int8_attention import (
        _step5_int8_cache_spec,
        configure_step5_int8_attention,
    )

    cfg = _cfg(
        "Step5ForCausalLM",
        block_size=16,
        ilu_kv={"scale_mode": "dynamic"},
    )
    plan = resolve_int8_kv_plan(cfg)
    assert plan is not None

    for bad_sw in (1024, (1023, 0)):
        attn = SimpleNamespace(
            _step5_int8_plan=plan,
            num_kv_heads=4,
            sliding_window=bad_sw,
        )
        with pytest.raises(ValueError, match="sliding_window=512"):
            _step5_int8_cache_spec(attn, cfg)

        attn_cfg = SimpleNamespace(
            impl=SimpleNamespace(
                num_heads=32,
                head_size=192,
                scale=192**-0.5,
                num_kv_heads=4,
                sliding_window=bad_sw,
            )
        )
        with pytest.raises(ValueError, match="sliding_window=512"):
            configure_step5_int8_attention(attn_cfg, plan, prefix="model.layers.0.attn")
