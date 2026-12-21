# SPDX-License-Identifier: Apache-2.0
"""Unit tests for unified P/D role, hardware, topology, and contract selection on ivcore11."""

from types import SimpleNamespace

import pytest


def _make_config(
    *,
    role: str = "kv_producer",
    tp: int = 1,
    pp: int = 8,
    dp: int = 1,
    ep: bool = True,
    n_routed_experts: int = 384,
    num_layers: int = 40,
    num_nextn: int = 3,
    hc_mult: int = 4,
    all2all_backend: str | None = None,
    enforce_eager: bool = False,
    cudagraph_mode=None,
    max_num_seqs: int | None = None,
    num_speculative_tokens: int = 5,
):
    hf_cfg = SimpleNamespace(
        n_routed_experts=n_routed_experts,
        dspark_n_routed_experts=128,
        num_experts_per_tok=6,
        hidden_size=5120,
        moe_intermediate_size=2304,
        n_shared_experts=1,
        swiglu_limit=10,
        num_hidden_layers=num_layers,
        num_nextn_predict_layers=num_nextn,
        hc_mult=hc_mult,
        first_k_dense_replace=1,
    )
    if all2all_backend is None and role == "kv_consumer":
        all2all_backend = "deepep_low_latency"
    cfg = SimpleNamespace(
        kv_transfer_config=SimpleNamespace(kv_role=role),
        parallel_config=SimpleNamespace(
            tensor_parallel_size=tp,
            pipeline_parallel_size=pp,
            data_parallel_size=dp,
            enable_expert_parallel=ep,
            use_ubatching=False,
            enable_eplb=False,
            all2all_backend=all2all_backend,
        ),
        model_config=SimpleNamespace(hf_config=hf_cfg, enforce_eager=enforce_eager),
        cache_config=SimpleNamespace(cache_dtype="bfloat16"),
    )
    if cudagraph_mode is not None:
        cfg.compilation_config = SimpleNamespace(cudagraph_mode=cudagraph_mode)
    if max_num_seqs is not None:
        cfg.scheduler_config = SimpleNamespace(max_num_seqs=max_num_seqs)
        cfg.speculative_config = SimpleNamespace(
            num_speculative_tokens=num_speculative_tokens
        )
    return cfg, hf_cfg


def test_unified_role_dispatch_prefill_vs_decode_tp1_vs_tp2(monkeypatch, tmp_path):
    from vllm_iluvatar.ilu_util import arch
    from vllm_iluvatar.models.deepseek_v41.perf.ivcore11 import config as pcfg

    monkeypatch.setattr(arch, "is_ivcore11", lambda: True)
    monkeypatch.setattr(pcfg, "decode_ll_uses_nvsm", lambda: True)
    monkeypatch.setenv("VLLM_ILU_DSV41_PERF", "1")
    monkeypatch.setenv("VLLM_ILU_V41_IXMM_LL_DECODE", "1")
    monkeypatch.setenv("VLLM_ILU_DSV41_DECODE_INDEXER_OPT", "1")
    monkeypatch.setenv("VLLM_ILU_DSV41_DECODE_ATTN_OPT", "1")
    monkeypatch.setenv("VLLM_ILU_DSV41_DECODE_MHC_OPT", "1")
    monkeypatch.setenv("VLLM_ILU_DSV41_PREFILL_ATTEST_DIR", str(tmp_path))

    # 1. kv_producer TP1xPP8 -> resolves to Stage 0/1 producer backends without touching Decode 501 paths
    p_cfg, p_hf = _make_config(role="kv_producer", tp=1, pp=8, dp=1)
    assert pcfg.is_prefill_target_501_config(p_cfg) is True
    assert pcfg.is_decode_target_501_config(p_cfg) is False
    p_sum = pcfg.log_role_backend_summary(p_cfg, p_hf)
    assert p_sum["role"] == "kv_producer"
    assert p_sum["topology"] == [1, 8, 1]
    assert p_sum["moe_backend"] == "prefill_moe_501"
    assert p_sum["attn_backend"] == "prefill_attn_501"
    assert p_sum["wqb_small_m_opt"] is False
    assert p_sum["mhc_backend"] == "ixformer_mhc"
    assert len(list(tmp_path.glob("role-dispatch-pid*.json"))) == 1

    monkeypatch.setenv("VLLM_ILU_DSV41_PREFILL_ATTN_OPT", "0")
    assert pcfg.resolve_attn_role_backend(
        p_cfg, "language_model.model.layers.1.attn", p_hf
    ) == ("ixformer_compact_mla", False)
    monkeypatch.delenv("VLLM_ILU_DSV41_PREFILL_ATTN_OPT", raising=False)

    # Backbone layers 0..39 resolve to prefill_moe_501 by default, fall back to
    # ixinfer_w4a8_tn_v2 when VLLM_ILU_DSV41_PREFILL_MOE_OPT=0, while DSpark draft layer 40 stays default_moe
    assert (
        pcfg.resolve_moe_role_backend(p_cfg, "language_model.model.layers.0.ffn", p_hf)
        == "prefill_moe_501"
    )
    assert (
        pcfg.resolve_moe_role_backend(p_cfg, "language_model.model.layers.40.ffn", p_hf)
        == "default_moe"
    )
    monkeypatch.setenv("VLLM_ILU_DSV41_PREFILL_MOE_OPT", "0")
    assert (
        pcfg.resolve_moe_role_backend(p_cfg, "language_model.model.layers.0.ffn", p_hf)
        == "ixinfer_w4a8_tn_v2"
    )
    monkeypatch.delenv("VLLM_ILU_DSV41_PREFILL_MOE_OPT", raising=False)

    # 2. kv_consumer TP1xDP16 -> resolves to IXMM LL decode + Decode 501 backends (and wqb_opt on draft L40..42)
    d1_cfg, d1_hf = _make_config(role="kv_consumer", tp=1, pp=1, dp=16)
    assert pcfg.is_prefill_target_501_config(d1_cfg) is False
    assert pcfg.is_decode_target_501_config(d1_cfg) is True
    d1_sum = pcfg.log_role_backend_summary(d1_cfg, d1_hf)
    assert d1_sum["moe_backend"] == "ixmm_ll_decode"
    assert d1_sum["attn_backend"] == "decode_attn_501"
    assert d1_sum["wqb_small_m_opt"] is True
    assert d1_sum["indexer_backend"] == "decode_indexer_501"
    assert d1_sum["mhc_backend"] == "decode_mhc_501"

    # Draft layer 40 on TP1 consumer keeps pure-SWA reader while enabling small-M wq_b
    draft_cfg, draft_hf = _make_config(
        role="kv_consumer", tp=1, pp=1, dp=16, n_routed_experts=128
    )
    assert pcfg.resolve_attn_role_backend(
        draft_cfg, "model.layers.40.attn", draft_hf
    ) == ("ixformer_mla", True)
    assert (
        pcfg.resolve_mhc_role_backend(draft_cfg, "model.layers.40", draft_hf)
        == "ixformer_mhc"
    )

    # 3. kv_consumer TP2xDP8 -> resolves to IXMM LL decode on EP16 TP2 as well
    d2_cfg, d2_hf = _make_config(role="kv_consumer", tp=2, pp=1, dp=8)
    assert pcfg.is_prefill_target_501_config(d2_cfg) is False
    assert pcfg.is_decode_target_501_config(d2_cfg) is True
    d2_sum = pcfg.log_role_backend_summary(d2_cfg, d2_hf)
    assert d2_sum["moe_backend"] == "ixmm_ll_decode"
    assert d2_sum["attn_backend"] == "decode_attn_501"
    assert d2_sum["indexer_backend"] == "decode_indexer_501"
    assert d2_sum["mhc_backend"] == "decode_mhc_501"


@pytest.mark.parametrize("ivcore11", [False])
def test_non_ivcore11_never_selects_501_backends(monkeypatch, ivcore11):
    from vllm_iluvatar.ilu_util import arch
    from vllm_iluvatar.models.deepseek_v41.perf.ivcore11 import config as pcfg

    monkeypatch.setattr(arch, "is_ivcore11", lambda: ivcore11)
    monkeypatch.setenv("VLLM_ILU_DSV41_PERF", "1")
    p_cfg, p_hf = _make_config(role="kv_producer", tp=1, pp=8, dp=1)
    d_cfg, d_hf = _make_config(role="kv_consumer", tp=1, pp=1, dp=16)
    assert pcfg.is_prefill_target_501_config(p_cfg) is False
    assert pcfg.is_decode_target_501_config(d_cfg) is False
    assert (
        pcfg.resolve_moe_role_backend(p_cfg, "model.layers.1.ffn", p_hf)
        == "default_moe"
    )
    assert (
        pcfg.resolve_moe_role_backend(d_cfg, "model.layers.1.ffn", d_hf)
        == "default_moe"
    )


@pytest.mark.parametrize(
    "backend,nvsm,ixmm_ll,tp,dp,expected",
    [
        ("deepep_low_latency", False, "1", 1, 16, "default_moe"),
        ("deepep_low_latency", True, "0", 1, 16, "default_moe"),
        ("deepep_low_latency", True, "1", 1, 16, "ixmm_ll_decode"),
        ("deepep_low_latency", True, "1", 2, 8, "ixmm_ll_decode"),
        ("allgather_reducescatter", False, "1", 1, 16, "default_moe"),
        ("allgather_reducescatter", True, "1", 1, 16, "default_moe"),
    ],
)
def test_decode_moe_backend_contract(
    monkeypatch, backend, nvsm, ixmm_ll, tp, dp, expected
):
    from vllm_iluvatar.ilu_util import arch
    from vllm_iluvatar.model_executor.layers.fused_moe import ilu_fused_moe_ep
    from vllm_iluvatar.models.deepseek_v41.perf.ivcore11 import config

    cfg, hf = _make_config(
        role="kv_consumer",
        tp=tp,
        pp=1,
        dp=dp,
        all2all_backend=backend,
    )
    monkeypatch.setattr(arch, "is_ivcore11", lambda: True)
    monkeypatch.setenv("VLLM_ILU_V41_IXMM_LL_DECODE", ixmm_ll)
    monkeypatch.setattr(ilu_fused_moe_ep, "_DECODE_EP_BACKEND", None)
    monkeypatch.setattr(config, "decode_ll_uses_nvsm", lambda: nvsm)
    assert config.resolve_moe_role_backend(cfg, "model.layers.1.ffn", hf) == expected


def _ensure_stub_dsv41_kernels(monkeypatch):
    import sys
    import types

    if "dsv41_kernels.ivcore11" in sys.modules:
        return
    try:
        import dsv41_kernels.ivcore11  # noqa: F401

        return
    except ImportError:
        pass
    pkg = types.ModuleType("dsv41_kernels")
    ivcore = types.ModuleType("dsv41_kernels.ivcore11")
    for sub in ("sparse_indexer",):
        mod = types.ModuleType(f"dsv41_kernels.ivcore11.{sub}")
        setattr(ivcore, sub, mod)
        monkeypatch.setitem(sys.modules, f"dsv41_kernels.ivcore11.{sub}", mod)
    ivcore.sparse_indexer.DECODE_HYBRID_CROSSOVER = 16384
    ivcore.sparse_indexer.EAGER_PREFILL_DENSE_CROSSOVER = 32768
    pkg.ivcore11 = ivcore
    monkeypatch.setitem(sys.modules, "dsv41_kernels", pkg)
    monkeypatch.setitem(sys.modules, "dsv41_kernels.ivcore11", ivcore)


def test_prefill_indexer_isolated_from_decode_and_attest_includes_mode(
    monkeypatch, tmp_path
):
    import sys

    _ensure_stub_dsv41_kernels(monkeypatch)
    sys.modules.pop(
        "vllm_iluvatar.models.deepseek_v41.perf.ivcore11.prefill_indexer_501", None
    )
    sys.modules.pop(
        "vllm_iluvatar.models.deepseek_v41.perf.ivcore11.decode_indexer_501", None
    )
    from vllm_iluvatar.models.deepseek_v41.perf.ivcore11 import (
        prefill_indexer_501 as p501,
    )

    assert (
        "vllm_iluvatar.models.deepseek_v41.perf.ivcore11.decode_indexer_501"
        not in sys.modules
    )
    p501._ATTESTED_KEYS.clear()
    monkeypatch.setenv("VLLM_ILU_DSV41_PREFILL_ATTEST_DIR", str(tmp_path))
    p501._maybe_attest_prefill_indexer(
        prefix="layer.20",
        op_name="dsv41_split",
        rows=128,
        max_kv_len=4096,
        candidate_mode="write",
    )
    p501._maybe_attest_prefill_indexer(
        prefix="layer.20",
        op_name="dsv41_split",
        rows=128,
        max_kv_len=4096,
        candidate_mode="consumer",
    )
    files = sorted(p.name for p in tmp_path.glob("prefill-indexer-*.json"))
    assert len(files) == 2
    assert any("write" in f for f in files)
    assert any("consumer" in f for f in files)
    p501._ATTESTED_KEYS.clear()


def test_dsv41_w8a8_gemm_format_selection(monkeypatch):
    from compressed_tensors.quantization import QuantizationStrategy
    from torch import nn

    from vllm_iluvatar.model_executor.layers.quantization.backends.grouped_bmm.deepseek_v4_wo_a import (
        IluV4W8A8BMMLinearMethod,
    )
    from vllm_iluvatar.model_executor.layers.quantization.compressed_tensors.schemes import (
        IluCompressedTensorsW8A8Int8,
    )
    from vllm_iluvatar.models.deepseek_v41.perf.ivcore11 import config as pcfg

    monkeypatch.delenv(pcfg.DSV41_W8A8_GEMM_FORMAT_ENV, raising=False)
    assert pcfg.dsv41_w8a8_gemm_format() is None

    scheme = IluCompressedTensorsW8A8Int8(
        strategy=QuantizationStrategy.CHANNEL,
        is_static_input_scheme=False,
        input_symmetric=True,
        ilu_params={
            "mixed_strategy": "CHANNEL",
            "gemm_format": "TN",
            "gemm_mode": "PERF",
        },
    )
    scheme.arch = "ivcore11"
    linear = nn.Module()
    linear.scheme = scheme
    wo_a = nn.Module()
    wo_a.quant_method = IluV4W8A8BMMLinearMethod(None, {"bmm_w8a8_gemm_format": "NN"})
    model = nn.Module()
    model.linear = linear
    model.wo_a = wo_a

    # Default ('auto') preserves perf_table NN layout and wo_a NN layout.
    assert pcfg.apply_w8a8_gemm_format(model) == 0
    assert scheme._choose_format(32768, 1280) == "NN"
    assert wo_a.quant_method.gemm_format == "NN"

    # Explicit TN applies uniformly without requiring kv_producer.
    monkeypatch.setenv(pcfg.DSV41_W8A8_GEMM_FORMAT_ENV, "tn")
    assert pcfg.dsv41_w8a8_gemm_format() == "TN"
    assert pcfg.apply_w8a8_gemm_format(model) == 2
    assert scheme._choose_format(32768, 1280) == "TN"
    assert scheme._choose_format(5120, 8192) == "TN"
    assert wo_a.quant_method.gemm_format == "TN"

    # Explicit NN overrides back to NN; invalid values raise ValueError.
    monkeypatch.setenv(pcfg.DSV41_W8A8_GEMM_FORMAT_ENV, "NN")
    assert pcfg.apply_w8a8_gemm_format(model) == 2
    assert scheme._choose_format(32768, 1024) == "NN"
    assert wo_a.quant_method.gemm_format == "NN"

    monkeypatch.setenv(pcfg.DSV41_W8A8_GEMM_FORMAT_ENV, "INVALID")
    with pytest.raises(ValueError, match=pcfg.DSV41_W8A8_GEMM_FORMAT_ENV):
        pcfg.dsv41_w8a8_gemm_format()


def test_dsv41_engram_wkv_int8_toggle_and_compile_factor(monkeypatch):
    from vllm import envs

    from vllm_iluvatar.models.deepseek_v41.perf.ivcore11 import config as pcfg

    monkeypatch.delenv(pcfg.DSV41_ENGRAM_WKV_INT8_ENV, raising=False)
    assert pcfg.dsv41_engram_wkv_int8_enabled() is True

    monkeypatch.setenv(pcfg.DSV41_ENGRAM_WKV_INT8_ENV, "0")
    assert pcfg.dsv41_engram_wkv_int8_enabled() is False

    monkeypatch.setattr(envs, "environment_variables", dict(envs.environment_variables))
    envs.environment_variables.pop(pcfg.DSV41_ENGRAM_WKV_INT8_ENV, None)
    cfg, _ = _make_config(role="kv_consumer", tp=1, pp=1, dp=16)
    pcfg.register_compile_factor(cfg)
    assert envs.environment_variables[pcfg.DSV41_ENGRAM_WKV_INT8_ENV]() is False
