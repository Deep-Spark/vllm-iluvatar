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
    monkeypatch.setenv("VLLM_ILU_DSV41_DECODE_MOE_44", "1")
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
    from vllm_iluvatar.models.deepseek_v41.perf.ivcore11 import config as pcfg

    monkeypatch.setattr(arch, "is_ivcore11", lambda: ivcore11)
    monkeypatch.setenv("VLLM_ILU_DSV41_PERF", "1")
    monkeypatch.setenv("VLLM_ILU_DSV41_DECODE_MOE_44", "1")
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
    "backend,nvsm,scoring,enforce_eager,cg_none,tp,dp,max_num_seqs,expected",
    [
        (
            "deepep_low_latency",
            False,
            "sqrtsoftplus",
            False,
            False,
            1,
            16,
            4,
            "default_moe",
        ),
        (
            "deepep_low_latency",
            True,
            "sqrtsoftplus",
            False,
            False,
            1,
            16,
            4,
            "decode_moe_501",
        ),
        (
            "deepep_low_latency",
            True,
            "sqrtsoftplus",
            False,
            False,
            1,
            16,
            5,
            "default_moe",
        ),
        (
            "deepep_low_latency",
            True,
            "sqrtsoftplus",
            False,
            False,
            2,
            8,
            8,
            "decode_moe_501",
        ),
        (
            "deepep_low_latency",
            True,
            "sqrtsoftplus",
            False,
            False,
            2,
            8,
            9,
            "default_moe",
        ),
        (
            "allgather_reducescatter",
            False,
            "sqrtsoftplus",
            False,
            False,
            1,
            16,
            4,
            "default_moe",
        ),
        (
            "allgather_reducescatter",
            False,
            "sqrtsoftplus",
            True,
            False,
            1,
            16,
            4,
            "decode_moe_501",
        ),
        (
            "allgather_reducescatter",
            False,
            "sqrtsoftplus",
            False,
            True,
            1,
            16,
            4,
            "decode_moe_501",
        ),
        (
            "allgather_reducescatter",
            True,
            "softmax",
            True,
            False,
            1,
            16,
            4,
            "default_moe",
        ),
    ],
)
def test_decode_moe_backend_contract(
    monkeypatch,
    backend,
    nvsm,
    scoring,
    enforce_eager,
    cg_none,
    tp,
    dp,
    max_num_seqs,
    expected,
):
    from vllm.config.compilation import CUDAGraphMode

    from vllm_iluvatar.ilu_util import arch
    from vllm_iluvatar.model_executor.layers.fused_moe import ilu_fused_moe_ep
    from vllm_iluvatar.models.deepseek_v41.perf.ivcore11 import config

    cfg, hf = _make_config(
        role="kv_consumer",
        tp=tp,
        pp=1,
        dp=dp,
        all2all_backend=backend,
        enforce_eager=enforce_eager,
        cudagraph_mode=CUDAGraphMode.NONE if cg_none else CUDAGraphMode.FULL,
        max_num_seqs=max_num_seqs,
        num_speculative_tokens=5,
    )
    hf.scoring_func = scoring
    monkeypatch.setattr(arch, "is_ivcore11", lambda: True)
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
    for sub in (
        "decode_expert",
        "ep_comm",
        "routed_expert",
        "router",
        "shared_expert",
        "sparse_indexer",
    ):
        mod = types.ModuleType(f"dsv41_kernels.ivcore11.{sub}")
        setattr(ivcore, sub, mod)
        monkeypatch.setitem(sys.modules, f"dsv41_kernels.ivcore11.{sub}", mod)
    ivcore.sparse_indexer.DECODE_HYBRID_CROSSOVER = 16384
    ivcore.sparse_indexer.EAGER_PREFILL_DENSE_CROSSOVER = 32768
    pkg.ivcore11 = ivcore
    monkeypatch.setitem(sys.modules, "dsv41_kernels", pkg)
    monkeypatch.setitem(sys.modules, "dsv41_kernels.ivcore11", ivcore)


def test_decode_moe_padding_respects_skip_padding_and_p21_prefix(monkeypatch):
    import torch
    from vllm import envs

    _ensure_stub_dsv41_kernels(monkeypatch)
    from vllm_iluvatar.models.deepseek_v41.perf.ivcore11 import (
        decode_moe_501 as moe,
    )
    from vllm_iluvatar.models.deepseek_v41.perf.ivcore11 import (
        moe_tensors,
    )

    all_true = torch.ones((6,), dtype=torch.bool)
    ctx = SimpleNamespace(is_padding=all_true, additional_kwargs={})
    bound = object.__new__(moe.Binding501)
    bound.dp = SimpleNamespace(
        rank_in_group=0,
        all_gatherv=lambda t, dim=0, sizes=None: torch.cat([t, t], dim=0),
    )
    monkeypatch.setattr(moe, "get_forward_context", lambda: ctx)

    # Default VLLM_MOE_SKIP_PADDING=0: stale graph-capture all-True mask must be ignored.
    monkeypatch.setenv("VLLM_MOE_SKIP_PADDING", "0")
    assert not envs.VLLM_MOE_SKIP_PADDING
    assert bound.padding() is None

    # P21 prefix explicitly tags prefix_decode_tokens -> mask must be honored & gathered.
    ctx.additional_kwargs = {"prefix_decode_tokens": 2}
    assert bound.padding() is all_true
    with bound.gathered_padding([6, 6]):
        assert bound.padding().shape == (12,)
    assert bound.padding() is all_true

    # Explicit VLLM_MOE_SKIP_PADDING=1: honors ctx.is_padding everywhere.
    ctx.additional_kwargs = {}
    monkeypatch.setenv("VLLM_MOE_SKIP_PADDING", "1")
    assert bound.padding() is all_true

    # moe_tensors.route guards against short padding mask broadcasting.
    monkeypatch.setattr(
        moe_tensors.router,
        "gemm_bf16_bf16_fp32",
        lambda x, gate, format="TN": torch.zeros((x.shape[0], 384)),
        raising=False,
    )
    monkeypatch.setattr(
        moe_tensors.router,
        "topk_hash_softplus_sqrt",
        lambda *a, **kw: None,
        raising=False,
    )
    w = SimpleNamespace(
        gate=torch.zeros((384, 4)),
        normalize=False,
        route_scale=1.0,
        bias=torch.zeros((384,)),
        vision_bias=None,
        sentinel=0,
    )
    with pytest.raises(AssertionError):
        moe_tensors.route(
            torch.zeros((4, 4)), None, torch.ones((1,), dtype=torch.bool), w
        )


def test_decode_moe_transport_cached_and_pure_uses_global_dp_max(monkeypatch):
    import torch

    _ensure_stub_dsv41_kernels(monkeypatch)
    from vllm_iluvatar.models.deepseek_v41.perf.ivcore11 import decode_moe_501 as moe

    moe._TRANSPORTS.clear()
    barriers = []
    created = []
    fake_comm = object()

    class _FakeTransport:
        def __init__(self, comm, expected_rank=None):
            self.comm = comm
            self.max_num_tokens = 24
            created.append((comm, expected_rank))

    monkeypatch.setattr(moe, "NvsmTransport", _FakeTransport)
    monkeypatch.setattr(moe.dist, "barrier", lambda group=None: barriers.append(group))

    b0 = object.__new__(moe.Binding501)
    b0._transport = None
    b0._comm = fake_comm
    b0.rank = 0
    b0.ep = SimpleNamespace(cpu_group="ep_cpu")
    b1 = object.__new__(moe.Binding501)
    b1._transport = None
    b1._comm = fake_comm
    b1.rank = 0
    b1.ep = SimpleNamespace(cpu_group="ep_cpu")

    tr0 = b0.transport
    tr1 = b1.transport
    assert tr0 is tr1
    assert len(created) == 1
    assert len(barriers) == 1
    assert b0.max_ll_tokens == 24
    assert b1.max_ll_tokens == 24
    moe._TRANSPORTS.clear()

    # Global DP max > max_ll_tokens must force pure=False even if local rank has 1 row.
    seen_pure = []
    monkeypatch.setattr(
        moe,
        "Binding501",
        lambda *a, **kw: SimpleNamespace(
            rank=0,
            tp_size=1,
            ll_enabled=True,
            max_ll_tokens=24,
            read_ids=False,
            weights=None,
            ep=SimpleNamespace(cpu_group="ep_cpu"),
            fixed_reserve_rows=0,
            mixed_reserve_rows=0,
            source_weight_format="x",
        ),
    )
    monkeypatch.setattr(
        moe,
        "forward_dp_ep",
        lambda x, ids, w, bound, pure: (seen_pure.append(pure) or x),
    )
    ctx = SimpleNamespace(
        dp_metadata=SimpleNamespace(
            num_tokens_across_dp_cpu=torch.tensor([1, 30], dtype=torch.int32)
        )
    )
    monkeypatch.setattr(moe, "get_forward_context", lambda: ctx)
    ffn = SimpleNamespace(
        forward=lambda *a, **kw: None,
        _is_all_ranks_decode_only=lambda: True,
        experts=SimpleNamespace(_encode_layer_name=lambda: "layer0"),
    )
    stub_vllm_cfg = SimpleNamespace(
        kv_transfer_config=SimpleNamespace(kv_role="kv_consumer")
    )
    moe.bind_decode_moe_501(ffn, vllm_config=stub_vllm_cfg, layer_id=1)
    ffn.forward(torch.zeros((1, 4)))
    assert seen_pure == [False]
    # Global DP max <= max_ll_tokens -> pure=True.
    ctx.dp_metadata.num_tokens_across_dp_cpu = torch.tensor([1, 24], dtype=torch.int32)
    ffn.forward(torch.zeros((1, 4)))
    assert seen_pure == [False, True]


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


@pytest.mark.parametrize("nvsm", [False, True])
def test_direct_w2_rejects_foreign_handle_before_touching_weights(monkeypatch, nvsm):
    from types import SimpleNamespace
    from unittest.mock import Mock

    _ensure_stub_dsv41_kernels(monkeypatch)
    from vllm_iluvatar.models.deepseek_v41.perf.ivcore11 import decode_moe_501 as moe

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


def test_decode_moe_router_splitk_falls_back_cleanly(monkeypatch):
    from vllm_iluvatar.ilu_util import arch
    from vllm_iluvatar.model_executor.layers.fused_moe import ilu_fused_moe_ep
    from vllm_iluvatar.models.deepseek_v41.perf.ivcore11 import config

    cfg, hf = _make_config(
        role="kv_consumer",
        tp=1,
        pp=1,
        dp=16,
        all2all_backend="deepep_low_latency",
        max_num_seqs=4,
        num_speculative_tokens=5,
    )
    hf.scoring_func = "sqrtsoftplus"
    monkeypatch.setattr(arch, "is_ivcore11", lambda: True)
    monkeypatch.setattr(ilu_fused_moe_ep, "_DECODE_EP_BACKEND", None)
    monkeypatch.setattr(config, "decode_ll_uses_nvsm", lambda: True)

    monkeypatch.setenv("VLLM_ILU_DS41_ROUTER_SPLITK", "1")
    assert (
        config.resolve_moe_role_backend(cfg, "model.layers.1.ffn", hf) == "default_moe"
    )
    monkeypatch.setenv("VLLM_ILU_DS41_ROUTER_SPLITK", "0")
    assert (
        config.resolve_moe_role_backend(cfg, "model.layers.1.ffn", hf)
        == "decode_moe_501"
    )


def test_decode_moe_diag_broadcast_uses_group_global_rank(monkeypatch, tmp_path):
    import torch

    _ensure_stub_dsv41_kernels(monkeypatch)
    from vllm_iluvatar.models.deepseek_v41.perf.ivcore11 import decode_moe_501 as moe

    monkeypatch.setenv("VLLM_ILU_DSV41_DECODE_MOE_44_DIAG_DIR", str(tmp_path))
    monkeypatch.setattr(
        moe.decode_expert, "workspace_size", lambda rows: rows * 8, raising=False
    )
    stub_weights = SimpleNamespace(
        gate=torch.zeros((384, 4)),
        w13=torch.zeros((1, 4, 4)),
        w2=torch.zeros((1, 4, 4)),
        shared_up=(torch.zeros((4, 4)),),
        shared_down=(torch.zeros((4, 4)),),
        fuse_activation_quant=False,
    )
    monkeypatch.setattr(
        moe,
        "Binding501",
        lambda *a, **kw: SimpleNamespace(
            rank=0,
            ep_rank=0,
            dp_rank=0,
            tp_rank=0,
            tp_size=1,
            d_chunk=400,
            ll_enabled=True,
            max_ll_tokens=24,
            read_ids=False,
            weights=stub_weights,
            ep=SimpleNamespace(cpu_group="ep_cpu_subgroup"),
            fixed_reserve_rows=0,
            mixed_reserve_rows=0,
            source_weight_format="x",
        ),
    )
    monkeypatch.setattr(moe, "forward_dp_ep", lambda x, *a, **kw: x)
    monkeypatch.setattr(moe, "get_forward_context", lambda: SimpleNamespace())
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)

    seen_broadcast = []
    monkeypatch.setattr(
        moe.dist,
        "get_global_rank",
        lambda group, group_rank: (
            16 if (group == "ep_cpu_subgroup" and group_rank == 0) else -1
        ),
    )
    monkeypatch.setattr(
        moe.dist,
        "broadcast_object_list",
        lambda obj, src, group=None: seen_broadcast.append((list(obj), src, group)),
    )

    ffn = SimpleNamespace(
        forward=lambda *a, **kw: None,
        _is_all_ranks_decode_only=lambda: True,
        experts=SimpleNamespace(_encode_layer_name=lambda: "layer0"),
    )
    stub_vllm_cfg = SimpleNamespace(
        kv_transfer_config=SimpleNamespace(kv_role="kv_consumer")
    )
    moe.bind_decode_moe_501(ffn, vllm_config=stub_vllm_cfg, layer_id=0)
    ffn.forward(torch.zeros((1, 4)))
    assert seen_broadcast == [([False], 16, "ep_cpu_subgroup")]
