# SPDX-License-Identifier: Apache-2.0
"""Unit tests for unified P/D role, hardware, topology, and contract selection in perf_150."""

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
    return (
        SimpleNamespace(
            kv_transfer_config=SimpleNamespace(kv_role=role),
            parallel_config=SimpleNamespace(
                tensor_parallel_size=tp,
                pipeline_parallel_size=pp,
                data_parallel_size=dp,
                enable_expert_parallel=ep,
                use_ubatching=False,
                enable_eplb=False,
            ),
            model_config=SimpleNamespace(hf_config=hf_cfg),
            cache_config=SimpleNamespace(cache_dtype="bfloat16"),
        ),
        hf_cfg,
    )


def test_unified_role_dispatch_prefill_vs_decode_tp1_vs_tp2(monkeypatch, tmp_path):
    from vllm_iluvatar.ilu_util import arch
    from vllm_iluvatar.models.deepseek_v41.perf_150 import config as pcfg

    monkeypatch.setattr(arch, "is_ivcore11", lambda: True)
    monkeypatch.setenv("ILUVATAR_DSV41_PERF_150", "1")
    monkeypatch.setenv("ILUVATAR_DSV41_DECODE_MOE_44", "1")
    monkeypatch.setenv("ILUVATAR_DSV41_DECODE_INDEXER_OPT", "1")
    monkeypatch.setenv("ILUVATAR_DSV41_DECODE_ATTN_OPT", "1")
    monkeypatch.setenv("ILUVATAR_DSV41_DECODE_MHC_OPT", "1")
    monkeypatch.setenv("ILUVATAR_DSV41_PREFILL_ATTEST_DIR", str(tmp_path))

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

    monkeypatch.setenv("ILUVATAR_DSV41_PREFILL_ATTN_OPT", "0")
    assert pcfg.resolve_attn_role_backend(
        p_cfg, "language_model.model.layers.1.attn", p_hf
    ) == ("ixformer_compact_mla", False)
    monkeypatch.delenv("ILUVATAR_DSV41_PREFILL_ATTN_OPT", raising=False)

    # Backbone layers 0..39 resolve to prefill_moe_501 by default, fall back to
    # ixinfer_w4a8_tn_v2 when ILUVATAR_DSV41_PREFILL_MOE_OPT=0, while DSpark draft layer 40 stays default_moe
    assert (
        pcfg.resolve_moe_role_backend(p_cfg, "language_model.model.layers.0.ffn", p_hf)
        == "prefill_moe_501"
    )
    assert (
        pcfg.resolve_moe_role_backend(p_cfg, "language_model.model.layers.40.ffn", p_hf)
        == "default_moe"
    )
    monkeypatch.setenv("ILUVATAR_DSV41_PREFILL_MOE_OPT", "0")
    assert (
        pcfg.resolve_moe_role_backend(p_cfg, "language_model.model.layers.0.ffn", p_hf)
        == "ixinfer_w4a8_tn_v2"
    )
    monkeypatch.delenv("ILUVATAR_DSV41_PREFILL_MOE_OPT", raising=False)

    # 2. kv_consumer TP1xDP16 -> resolves to Decode 501 backends (and wqb_opt on draft L40..42)
    d1_cfg, d1_hf = _make_config(role="kv_consumer", tp=1, pp=1, dp=16)
    assert pcfg.is_prefill_target_501_config(d1_cfg) is False
    assert pcfg.is_decode_target_501_config(d1_cfg) is True
    d1_sum = pcfg.log_role_backend_summary(d1_cfg, d1_hf)
    assert d1_sum["moe_backend"] == "decode_moe_501"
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

    # 3. kv_consumer TP2xDP8 (frozen pre-integration) -> falls back cleanly to stock TP2 path
    d2_cfg, d2_hf = _make_config(role="kv_consumer", tp=2, pp=1, dp=8)
    assert pcfg.is_prefill_target_501_config(d2_cfg) is False
    if (2, 1, 8) not in pcfg.DECODE_TARGET_TOPOLOGIES_501:
        assert pcfg.is_decode_target_501_config(d2_cfg) is False
        d2_sum = pcfg.log_role_backend_summary(d2_cfg, d2_hf)
        assert d2_sum["moe_backend"] == "default_moe"
        assert d2_sum["attn_backend"] == "ixformer_mla"
        assert d2_sum["indexer_backend"] == "ixformer_split_int8"
        assert d2_sum["mhc_backend"] == "ixformer_mhc"


@pytest.mark.parametrize("ivcore11", [False])
def test_non_ivcore11_never_selects_501_backends(monkeypatch, ivcore11):
    from vllm_iluvatar.ilu_util import arch
    from vllm_iluvatar.models.deepseek_v41.perf_150 import config as pcfg

    monkeypatch.setattr(arch, "is_ivcore11", lambda: ivcore11)
    monkeypatch.setenv("ILUVATAR_DSV41_PERF_150", "1")
    monkeypatch.setenv("ILUVATAR_DSV41_DECODE_MOE_44", "1")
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
    "backend,nvsm,scoring,expected",
    [
        ("deepep_low_latency", False, "sqrtsoftplus", "default_moe"),
        ("deepep_low_latency", True, "sqrtsoftplus", "decode_moe_501"),
        ("allgather_reducescatter", False, "sqrtsoftplus", "decode_moe_501"),
        ("allgather_reducescatter", True, "softmax", "default_moe"),
    ],
)
def test_decode_moe_backend_contract(monkeypatch, backend, nvsm, scoring, expected):
    from vllm_iluvatar.ilu_util import arch
    from vllm_iluvatar.model_executor.layers.fused_moe import ilu_fused_moe_ep
    from vllm_iluvatar.models.deepseek_v41.perf_150 import config

    cfg, hf = _make_config(role="kv_consumer", tp=1, pp=1, dp=16)
    cfg.parallel_config.all2all_backend = backend
    hf.scoring_func = scoring
    monkeypatch.setattr(arch, "is_ivcore11", lambda: True)
    monkeypatch.setattr(ilu_fused_moe_ep, "_DECODE_EP_BACKEND", None)
    monkeypatch.setattr(config, "decode_ll_uses_nvsm", lambda: nvsm)
    assert config.resolve_moe_role_backend(cfg, "model.layers.1.ffn", hf) == expected


@pytest.mark.parametrize("nvsm", [False, True])
def test_direct_w2_rejects_foreign_handle_before_touching_weights(monkeypatch, nvsm):
    from types import SimpleNamespace
    from unittest.mock import Mock

    from vllm_iluvatar.models.deepseek_v41.perf_150 import decode_moe_501 as moe

    routed = Mock()
    ffn = SimpleNamespace(
        experts=SimpleNamespace(
            routed_experts=routed,
            moe_config=SimpleNamespace(
                moe_parallel_config=SimpleNamespace(
                    all2all_backend="deepep_low_latency"
                )
            ),
        ),
        _get_forward_dp_ep_ll_all2all=Mock(return_value=(None, object())),
    )
    monkeypatch.setattr(moe, "decode_ll_requested", lambda backend: True)
    monkeypatch.setattr(moe, "decode_ll_uses_nvsm", lambda: nvsm)
    fold = Mock(side_effect=AssertionError("unexpected weight conversion"))
    monkeypatch.setattr(moe, "_prepare_foldq_weights", fold)
    with pytest.raises(ValueError, match="NVSM"):
        moe.Binding501(ffn, None, layer_id=1, keep_original=False)
    fold.assert_not_called()
    routed._ensure_moe_quant_config_init.assert_not_called()
