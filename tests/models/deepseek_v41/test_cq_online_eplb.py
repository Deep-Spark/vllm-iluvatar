# SPDX-License-Identifier: Apache-2.0
"""Unit tests for V4.1 CQ EP16 Target+Draft OnlineEPLB integration."""

from __future__ import annotations

import sys
from contextlib import nullcontext
from types import ModuleType, SimpleNamespace
from unittest.mock import Mock, patch

import pytest
import torch


def _make_op_mock(arity: int, return_value=None, *, required: int | None = None) -> Mock:
    if required is None:
        required = 4 if arity <= 6 else 9
    args = [
        SimpleNamespace(has_default_value=(lambda i=i: i >= required))
        for i in range(arity)
    ]
    op = Mock(return_value=return_value)
    op.default = SimpleNamespace(_schema=SimpleNamespace(arguments=args))
    return op


def _make_vllm_config(
    cudagraph_mode,
    *,
    model_type="deepseek_v41",
    enable_sleep_mode=False,
    enable_elastic_ep=False,
    weight_transfer_config=None,
    offload_config=None,
    cache_config=None,
):
    parallel_config = SimpleNamespace(
        data_parallel_size=16,
        tensor_parallel_size=1,
        pipeline_parallel_size=1,
        prefill_context_parallel_size=1,
        enable_expert_parallel=True,
        enable_elastic_ep=enable_elastic_ep,
        enable_eplb=False,
        use_ubatching=False,
    )
    return SimpleNamespace(
        use_v2_model_runner=True,
        parallel_config=parallel_config,
        weight_transfer_config=weight_transfer_config,
        offload_config=offload_config,
        cache_config=cache_config,
        compilation_config=SimpleNamespace(cudagraph_mode=cudagraph_mode),
        model_config=SimpleNamespace(
            enable_sleep_mode=enable_sleep_mode,
            enable_cumem_allocator=False,
            hf_text_config=SimpleNamespace(model_type=model_type),
        ),
    )


def test_prepare_eplb_packet_normalizes_transposed_and_detached_views():
    pytest.importorskip("dsv41_kernels.ivcore30")
    from vllm_iluvatar.models.deepseek_v41.perf.routed_experts import (
        _prepare_eplb_packet,
    )

    x_t = torch.zeros((5184, 1), dtype=torch.int8).T
    assert x_t.stride() == (1, 1)
    w = torch.tensor([[0.25, 0.5, 0.25]], dtype=torch.float32)
    ids = torch.tensor([[3, 7, 11]], dtype=torch.int32)
    out = _prepare_eplb_packet(x_t, w, ids, 3)
    assert out.stride() == (5184, 1)
    assert torch.equal(out[:, 5124:5136].view(torch.float32), w)
    assert torch.equal(out[:, 5148:5160].view(torch.int32), ids)
    assert torch.equal(
        out[:, 5160:5172].view(torch.int32),
        torch.full((1, 3), -1, dtype=torch.int32),
    )

    src = torch.zeros((4, 5184), dtype=torch.int8)
    src_w = src[:, 5124:5136].view(torch.float32)
    src_i = src[:, 5148:5160].view(torch.int32)
    src_w.fill_(0.5)
    src_i.copy_(torch.arange(12, dtype=torch.int32).reshape(4, 3))
    detached = src.clone()
    detached[:, 5124:5172].zero_()
    out2 = _prepare_eplb_packet(detached, src_w, src_i, 3)
    assert out2.stride() == (5184, 1)
    assert torch.equal(out2[:, 5124:5136].view(torch.float32), src_w)
    assert torch.equal(out2[:, 5148:5160].view(torch.int32), src_i)
    assert torch.equal(
        out2[:, 5160:5172].view(torch.int32),
        torch.full((4, 3), -1, dtype=torch.int32),
    )


@pytest.mark.parametrize("prep_arity,grouped_arity", [(6, 10), (5, 9)])
def test_draft_packet_eplb_current_and_legacy_schemas(prep_arity, grouped_arity):
    pytest.importorskip("dsv41_kernels.ivcore30")
    from vllm_iluvatar.models.deepseek_v41.perf import routed_experts as re_mod

    tokens, eplb_slots = 8, 16
    rows = tokens * 3
    alloc_rows = rows if prep_arity >= 6 else tokens * 6
    packet = torch.zeros((tokens, 5184), dtype=torch.int8)
    packet[:, 5124:5148].view(torch.float32).fill_(0.5)
    packet[:, 5148:5172].view(torch.int32).zero_()
    weights = packet[:, 5124:5136].view(torch.float32)
    ids = packet[:, 5148:5160].view(torch.int32)

    layer = SimpleNamespace(
        top_k=3,
        global_num_experts=128,
        local_num_experts=8,
        _eplb_meta=torch.zeros((384,), dtype=torch.int32),
        _eplb_hist=torch.zeros((384,), dtype=torch.int32),
        _eplb_w13=torch.empty((eplb_slots, 9, 5120, 256), dtype=torch.int8, device="meta"),
        _eplb_s13=torch.empty((eplb_slots, 4608), dtype=torch.float32, device="meta"),
        _eplb_w2=torch.empty((eplb_slots, 10, 2304, 256), dtype=torch.int8, device="meta"),
        _eplb_s2=torch.empty((eplb_slots, 5120), dtype=torch.float32, device="meta"),
        w13_weight=torch.empty((8, 9, 5120, 256), dtype=torch.int8, device="meta"),
        w13_weight_scale=torch.empty((8, 4608), dtype=torch.float32, device="meta"),
        w2_weight=torch.empty((8, 10, 2304, 256), dtype=torch.int8, device="meta"),
        w2_weight_scale=torch.empty((8, 5120), dtype=torch.float32, device="meta"),
    )

    prep_mock = _make_op_mock(
        prep_arity,
        return_value=(
            torch.zeros((alloc_rows, 5120), dtype=torch.int8),
            torch.zeros((alloc_rows,), dtype=torch.float32),
            torch.zeros((eplb_slots, 2), dtype=torch.int32),
            torch.zeros((tokens + 1,), dtype=torch.int32),
            torch.zeros((alloc_rows,), dtype=torch.int32),
            torch.zeros((alloc_rows,), dtype=torch.float32),
            torch.zeros((1,), dtype=torch.int32),
        ),
    )
    w13_mock = _make_op_mock(grouped_arity)
    w2_mock = _make_op_mock(grouped_arity)
    fake_routed = SimpleNamespace(
        draft_moe_prepare_16_top3=Mock(),
        draft_grouped_w13_16=w13_mock,
        draft_routed_swiglu_2304=Mock(),
        draft_grouped_w2_16=w2_mock,
        draft_weighted_reduce_bf16=Mock(),
    )
    fake_p2p = SimpleNamespace(prepare_moe_eplb=prep_mock)

    method = object.__new__(re_mod.CQOnlineW4A8)
    with (
        patch.object(re_mod, "routed_expert", fake_routed),
        patch.object(re_mod, "ep_comm", fake_p2p),
        patch.object(re_mod, "_get_ilu_output_scale", return_value=1.0),
        patch.object(torch.cuda, "is_initialized", return_value=True),
        patch.object(torch.cuda, "is_current_stream_capturing", return_value=True),
    ):
        method._draft_packet(layer, packet, weights, ids, 0)

    fake_routed.draft_moe_prepare_16_top3.assert_not_called()
    prep_args = prep_mock.call_args.args
    assert prep_args[1] is layer._eplb_meta
    assert prep_args[2] is layer._eplb_hist
    assert prep_args[3] == eplb_slots
    if prep_arity >= 6:
        assert len(prep_args) == 6 and prep_args[4] is None and prep_args[5] == 3
    else:
        assert len(prep_args) == 4
        passed_pkt = prep_args[0]
        assert passed_pkt is not packet
        assert torch.equal(
            passed_pkt[:, 5160:5172].view(torch.int32),
            torch.full((tokens, 3), -1, dtype=torch.int32),
        )
        assert torch.equal(
            packet[:, 5160:5172].view(torch.int32),
            torch.zeros((tokens, 3), dtype=torch.int32),
        )

    assert w13_mock.call_args.args[2] is layer._eplb_w13
    assert w2_mock.call_args.args[2] is layer._eplb_w2
    if grouped_arity >= 10:
        assert len(w13_mock.call_args.args) == 10 and w13_mock.call_args.args[-1] == 128
        assert len(w2_mock.call_args.args) == 10 and w2_mock.call_args.args[-1] == 128
    else:
        assert len(w13_mock.call_args.args) == 9
        assert len(w2_mock.call_args.args) == 9

    # Eager call (outside graph capture) must suppress histogram updates.
    prep_mock.reset_mock()
    with (
        patch.object(re_mod, "routed_expert", fake_routed),
        patch.object(re_mod, "ep_comm", fake_p2p),
        patch.object(re_mod, "_get_ilu_output_scale", return_value=1.0),
        patch.object(torch.cuda, "is_initialized", return_value=True),
        patch.object(torch.cuda, "is_current_stream_capturing", return_value=False),
    ):
        method._draft_packet(layer, packet, weights, ids, 0)
    assert prep_mock.call_args.args[2] is None


@pytest.mark.parametrize(
    "top_k,global_experts,local_experts,cg_mode_name,expect_registered,expect_slots",
    [
        (6, 384, 24, "FULL_DECODE_ONLY", True, True),
        (3, 128, 8, "FULL_DECODE_ONLY", True, False),
        (6, 384, 24, "NONE", False, True),
        (3, 128, 8, "NONE", False, False),
    ],
)
def test_process_weights_registration_gated_by_eligibility(
    monkeypatch,
    top_k,
    global_experts,
    local_experts,
    cg_mode_name,
    expect_registered,
    expect_slots,
):
    pytest.importorskip("dsv41_kernels.ivcore30")
    import vllm.envs as envs
    from vllm.config.compilation import CUDAGraphMode
    from vllm_iluvatar.models.deepseek_v41.perf import routed_experts as re_mod

    monkeypatch.setattr(envs, "VLLM_ILU_DSV41_PERF", True, raising=False)
    vllm_cfg = _make_vllm_config(getattr(CUDAGraphMode, cg_mode_name))

    registered = []
    fake_eplb = SimpleNamespace(register_layer=lambda layer: registered.append(layer))

    class _CudaMarkedMetaParam(torch.nn.Parameter):
        @property
        def is_cuda(self) -> bool:
            return True

    layer = torch.nn.Module()
    layer.layer_name = "test_moe"
    layer.top_k = top_k
    layer.global_num_experts = global_experts
    layer.local_num_experts = local_experts
    layer.moe_config = SimpleNamespace(ep_rank=0)
    layer.w13_weight = _CudaMarkedMetaParam(
        torch.empty((local_experts, 5120, 2304), dtype=torch.int8, device="meta"),
        requires_grad=False,
    )
    layer.w2_weight = _CudaMarkedMetaParam(
        torch.empty((local_experts, 2304, 2560), dtype=torch.int8, device="meta"),
        requires_grad=False,
    )
    layer.w13_weight_scale = torch.nn.Parameter(
        torch.empty((local_experts, 4608), dtype=torch.float32, device="meta"),
        requires_grad=False,
    )
    layer.w2_weight_scale = torch.nn.Parameter(
        torch.empty((local_experts, 5120), dtype=torch.float32, device="meta"),
        requires_grad=False,
    )

    method = object.__new__(re_mod.CQOnlineW4A8)
    method._converted = set()
    with (
        patch.object(
            re_mod.IluMxfp4ToW4A8NNMoEMethod, "process_weights_after_loading"
        ),
        patch.object(
            re_mod.routed_expert,
            "pack_moe_w13_panels",
            side_effect=lambda w, allow_any_experts=True: torch.empty(
                (w.shape[0], 9, 5120, 256), dtype=torch.int8, device="meta"
            ),
        ),
        patch.object(
            re_mod.routed_expert,
            "pack_moe_w2",
            side_effect=lambda w, allow_any_experts=True: torch.empty(
                (w.shape[0], 10, 2304, 256), dtype=torch.int8, device="meta"
            ),
        ),
        patch.object(re_mod.routed_expert, "swizzle_n32", side_effect=lambda t: t),
        patch("vllm.config.get_current_vllm_config", return_value=vllm_cfg),
        patch.object(re_mod, "online_eplb", fake_eplb),
    ):
        method.process_weights_after_loading(layer)

    assert registered == ([layer] if expect_registered else [])
    assert hasattr(layer, "_cq_ep16_slots") is expect_slots


@pytest.mark.parametrize("p2p_ns_kind", ["missing", "five_required"])
def test_target_static_fallback_skips_missing_or_incompatible_prepare_moe_eplb(
    p2p_ns_kind,
):
    pytest.importorskip("dsv41_kernels.ivcore30")
    from vllm_iluvatar.models.deepseek_v41.perf import routed_experts as re_mod

    tokens = 4
    raw = torch.zeros((tokens * 5184 + 64,), dtype=torch.int8)
    pad = (64 - (raw.data_ptr() % 64)) % 64
    packet = raw[pad : pad + tokens * 5184].view(tokens, 5184)
    weights = packet[:, 5124:5148].view(torch.float32)
    ids = packet[:, 5148:5172].view(torch.int32)

    layer = SimpleNamespace(
        top_k=6,
        global_num_experts=384,
        local_num_experts=24,
        swiglu_limit=10,
        activation=SimpleNamespace(value="silu"),
        moe_config=SimpleNamespace(ep_rank=0),
        _cq_ep16_slots=torch.zeros((384,), dtype=torch.int32),
        w13_weight=torch.empty((24, 9, 5120, 256), dtype=torch.int8, device="meta"),
        w13_weight_scale=torch.empty((24, 4608), dtype=torch.float32, device="meta"),
        w2_weight=torch.empty((24, 10, 2304, 256), dtype=torch.int8, device="meta"),
        w2_weight_scale=torch.empty((24, 5120), dtype=torch.float32, device="meta"),
    )
    prep_static = Mock(
        return_value=(
            torch.zeros((tokens * 6, 5120), dtype=torch.int8),
            torch.zeros((tokens * 6,), dtype=torch.float32),
            torch.zeros((24, 2), dtype=torch.int32),
            torch.zeros((tokens + 1,), dtype=torch.int32),
            torch.zeros((tokens * 6,), dtype=torch.int32),
            torch.zeros((tokens * 6,), dtype=torch.float32),
            torch.zeros((1,), dtype=torch.int32),
        )
    )
    bad_prep = _make_op_mock(5, required=5)
    p2p_ns = (
        SimpleNamespace()
        if p2p_ns_kind == "missing"
        else SimpleNamespace(prepare_moe_eplb=bad_prep)
    )
    method = object.__new__(re_mod.CQOnlineW4A8)
    method.gemm1_info = SimpleNamespace(pad_k=5120, get_pad_n=lambda: 4608)
    method.gemm2_info = SimpleNamespace(pad_k=2304, get_pad_n=lambda: 5120)
    with (
        patch.object(re_mod, "ep_comm", p2p_ns),
        patch.object(re_mod.routed_expert, "prepare_moe", prep_static),
        patch.object(
            method,
            "_group_gemm",
            side_effect=lambda *args, **kwargs: torch.zeros(
                (tokens * 6, 4608), dtype=torch.bfloat16
            ),
        ),
        patch.object(
            re_mod.routed_expert,
            "routed_swiglu_quant",
            return_value=(
                torch.zeros((tokens * 6, 2304), dtype=torch.int8),
                torch.zeros((tokens * 6,), dtype=torch.float32),
            ),
        ),
        patch.object(
            re_mod.routed_expert,
            "ep8_weighted_bf16",
            return_value=torch.zeros((tokens, 5120), dtype=torch.bfloat16),
        ),
    ):
        method._apply_group_gemm(
            layer, (packet, 5120, torch.bfloat16), weights, ids, None
        )

    prep_static.assert_called_once()
    bad_prep.assert_not_called()


@pytest.mark.parametrize("capturing", [False, True])
def test_p2p_owner_path_gates_eplb_hist_by_graph_capture(capturing):
    pytest.importorskip("dsv41_kernels.ivcore30")
    from vllm_iluvatar.models.deepseek_v41.perf import moe as moe_mod

    rows = 30
    sizes = [rows] * 16
    meta = SimpleNamespace(
        all_ranks_decode_only=True,
        num_tokens_across_dp_cpu=torch.tensor(sizes),
        get_chunk_sizes_across_dp_rank=lambda: sizes,
    )
    ctx = SimpleNamespace(dp_metadata=meta, is_padding=None)
    hist_sentinel = torch.zeros((384,), dtype=torch.int32)
    seen_hist = []

    runner = moe_mod.CQMoERunner.__new__(moe_mod.CQMoERunner)
    torch.nn.Module.__init__(runner)
    runner.routed_input_transform = None
    runner.router = SimpleNamespace(top_k=6)
    runner._compact_gate_supported = lambda: True
    runner._sequence_parallel_context = nullcontext
    runner._shared_experts = Mock()
    runner.routed_experts = SimpleNamespace(
        _eplb_hist=hist_sentinel,
        _ensure_moe_quant_config_init=lambda: None,
    )
    runner._ag_shared_overlap_enabled = False
    runner._maybe_combine = Mock()
    runner._joint_gate_shared = lambda *args: None
    runner._local_packet = lambda x, *args: torch.zeros(len(x), 5184, dtype=torch.int8)

    fake_ep_p2p = SimpleNamespace(
        try_run_ep_p2p_moe=lambda r, *args: (
            seen_hist.append(r.routed_experts._eplb_hist)
            or torch.zeros((rows, 5120), dtype=torch.bfloat16)
        )
    )
    group = Mock(world_size=16, rank_in_group=0)
    x = torch.zeros(rows, 5120, dtype=torch.bfloat16)
    q = torch.zeros(rows, 5120, dtype=torch.int8)
    s = torch.ones(rows, 1)

    with (
        patch.object(moe_mod, "get_forward_context", return_value=ctx),
        patch.object(moe_mod, "get_dp_group", return_value=group),
        patch.object(moe_mod, "ep_p2p", fake_ep_p2p),
        patch.object(torch.cuda, "is_initialized", return_value=True),
        patch.object(torch.cuda, "is_current_stream_capturing", return_value=capturing),
    ):
        runner._forward_impl(x, None, (q, s, x.dtype))

    assert seen_hist == ([hist_sentinel] if capturing else [None])
    assert runner.routed_experts._eplb_hist is hist_sentinel


def test_worker_eplb_eligibility_opt_out_and_exclusions(monkeypatch):
    from vllm.config.compilation import CUDAGraphMode
    import vllm.envs as envs
    from vllm_iluvatar.models.deepseek_v41.perf import cq_online_eplb_eligible

    monkeypatch.setattr(envs, "VLLM_ILU_DSV41_PERF", True, raising=False)
    monkeypatch.setattr(envs, "VLLM_ENABLE_STARTUP_PLAN", False, raising=False)
    assert cq_online_eplb_eligible(_make_vllm_config(CUDAGraphMode.FULL_DECODE_ONLY))

    assert not cq_online_eplb_eligible(
        _make_vllm_config(CUDAGraphMode.FULL_DECODE_ONLY, enable_sleep_mode=True)
    )
    assert not cq_online_eplb_eligible(
        _make_vllm_config(CUDAGraphMode.FULL_DECODE_ONLY, enable_elastic_ep=True)
    )
    assert not cq_online_eplb_eligible(
        _make_vllm_config(
            CUDAGraphMode.FULL_DECODE_ONLY,
            weight_transfer_config=SimpleNamespace(backend="nccl"),
        )
    )
    assert not cq_online_eplb_eligible(
        _make_vllm_config(
            CUDAGraphMode.FULL_DECODE_ONLY,
            cache_config=SimpleNamespace(cache_dtype="bfloat16"),
        )
    )
    assert not cq_online_eplb_eligible(
        _make_vllm_config(
            CUDAGraphMode.FULL_DECODE_ONLY,
            cache_config=SimpleNamespace(kv_cache_memory_bytes=10 << 30),
        )
    )
    assert not cq_online_eplb_eligible(
        _make_vllm_config(
            CUDAGraphMode.FULL_DECODE_ONLY,
            cache_config=SimpleNamespace(num_gpu_blocks_override=1024),
        )
    )
    assert not cq_online_eplb_eligible(
        _make_vllm_config(
            CUDAGraphMode.FULL_DECODE_ONLY,
            offload_config=SimpleNamespace(
                prefetch=SimpleNamespace(offload_group_size=8),
                uva=SimpleNamespace(cpu_offload_gb=0),
            ),
        )
    )

    monkeypatch.setenv("VLLM_ILU_DSV41_ONLINE_EPLB", "0")
    assert not cq_online_eplb_eligible(
        _make_vllm_config(CUDAGraphMode.FULL_DECODE_ONLY)
    )
    monkeypatch.delenv("VLLM_ILU_DSV41_ONLINE_EPLB", raising=False)

    monkeypatch.setattr(envs, "VLLM_ENABLE_STARTUP_PLAN", True, raising=False)
    assert not cq_online_eplb_eligible(
        _make_vllm_config(CUDAGraphMode.FULL_DECODE_ONLY)
    )


def test_worker_eplb_lifecycle_kv_deduction_replay_and_shutdown(monkeypatch):
    from vllm.config.compilation import CUDAGraphMode
    import vllm.envs as envs
    from vllm.v1.worker import gpu_worker as base_gw_mod
    from vllm_iluvatar.v1.worker import gpu_worker as gw_mod

    monkeypatch.setattr(envs, "VLLM_ILU_DSV41_PERF", True, raising=False)
    monkeypatch.setattr(envs, "VLLM_ENABLE_STARTUP_PLAN", False, raising=False)
    monkeypatch.setattr(envs, "VLLM_ILU_FLASH_ATTN_QUANT_TYPE", "", raising=False)
    monkeypatch.setattr(envs, "VLLM_ILU_MLA_ATTN_QUANT_TYPE", "", raising=False)

    calls = []
    eplb_delta_bytes = 6 << 30
    mem_usage = [20 << 30]
    static_kv_budget = 28 << 30

    fake_layer = SimpleNamespace(_eplb_w13="w13", _eplb_meta="meta", _eplb_hist="hist")
    fake_eplb = ModuleType("vllm_iluvatar.models.deepseek_v41.perf.online_eplb")
    fake_eplb._LAYERS = [fake_layer]
    fake_eplb._DRAFT_LAYERS = [SimpleNamespace()]
    fake_eplb._INITIALIZED = False
    fake_eplb._group_registry_signature = lambda layers: 1

    def _fake_init(dp_grp):
        mem_usage[0] += eplb_delta_bytes
        fake_eplb._INITIALIZED = True

    fake_eplb.init_eplb_buffers = _fake_init
    fake_eplb.on_eplb_replay = lambda t_rows, d_rows=0: calls.append((t_rows, d_rows))
    fake_ep_p2p = ModuleType("vllm_iluvatar.models.deepseek_v41.perf.ep_p2p")
    fake_ep_p2p.cached_context = lambda group, experts, k: (experts, k) in {(24, 6), (8, 3)} or None
    import vllm_iluvatar.models.deepseek_v41.perf as perf_pkg
    from dsv41_kernels.ivcore30 import ep_comm as cq_ep_comm

    mgr = SimpleNamespace(
        _capture_mem_samples=None,
        _graphs_captured=True,
        run_fullgraph=lambda desc: f"t:{desc.num_tokens}",
    )
    draft_mgr = SimpleNamespace(
        _capture_mem_samples=None,
        _graphs_captured=True,
        run_fullgraph=lambda desc: f"d:{desc.num_tokens}",
    )

    vllm_cfg = _make_vllm_config(CUDAGraphMode.FULL_DECODE_ONLY)
    worker = object.__new__(gw_mod.IluWorker)
    worker.local_rank = 0
    worker.rank = 0
    worker.device = torch.device("cpu")
    worker.vllm_config = vllm_cfg
    worker.parallel_config = vllm_cfg.parallel_config
    worker.use_v2_model_runner = True
    worker.available_kv_cache_memory_bytes = 0
    class _FakeRunner:
        def __init__(self):
            self.model = torch.nn.Module()
            self.model_memory_usage = 20 << 30
            self.cudagraph_manager = mgr
            self.speculator = SimpleNamespace(query_cudagraph_manager=draft_mgr)
            self.execute_model_state = None

    worker.model_runner = _FakeRunner()
    worker._get_onchip_checker = lambda: SimpleNamespace(
        start=lambda *a, **k: None, free=lambda: None
    )
    worker._get_hbm_ecc_monitor = lambda: SimpleNamespace(
        start=lambda *a, **k: None, free=lambda: None
    )
    worker._configure_eager_pp_exchange = lambda: None

    dp_grp = SimpleNamespace(world_size=16, cpu_group="cpu_pg")
    ep_grp = SimpleNamespace(
        device_communicator=SimpleNamespace(
            pynccl_comm=SimpleNamespace(disabled=False)
        )
    )
    prep_mock = _make_op_mock(6)

    with (
        patch.dict(
            sys.modules,
            {
                "vllm_iluvatar.models.deepseek_v41.perf.online_eplb": fake_eplb,
                "vllm_iluvatar.models.deepseek_v41.perf.ep_p2p": fake_ep_p2p,
            },
        ),
        patch.object(perf_pkg, "online_eplb", fake_eplb, create=True),
        patch.object(perf_pkg, "ep_p2p", fake_ep_p2p, create=True),
        patch.object(cq_ep_comm, "prepare_moe_eplb", prep_mock),
        patch.object(
            base_gw_mod.Worker,
            "determine_available_memory",
            lambda self: static_kv_budget,
        ),
        patch.object(
            base_gw_mod.Worker,
            "compile_or_warm_up_model",
            lambda self: (
                mgr.run_fullgraph(SimpleNamespace(num_tokens=256, uniform_token_count=6))
                and "ok"
            ),
        ),
        patch.object(base_gw_mod.Worker, "sample_tokens", lambda self, g: "sampled"),
        patch(
            "vllm_iluvatar.models.deepseek_v41.compressed_kv.main_kv_format",
            return_value=None,
        ),
        patch(
            "vllm_iluvatar.models.deepseek_v41.indexer_kv.indexer_kv_layout",
            return_value=None,
        ),
        patch.object(
            gw_mod.current_platform,
            "device_id_to_physical_device_id",
            return_value=0,
        ),
        patch(
            "vllm.utils.mem_utils.DeviceMemoryProfiler.current_memory_usage",
            side_effect=lambda: mem_usage[0],
        ),
        patch("vllm.distributed.get_dp_group", return_value=dp_grp),
        patch("vllm.distributed.get_ep_group", return_value=ep_grp),
        patch.object(gw_mod.dist, "all_reduce"),
        patch.object(torch.cuda, "is_current_stream_capturing", return_value=False),
    ):
        avail = worker.determine_available_memory()
        assert worker._cq_online_eplb_active is True
        assert worker.model_runner.model_memory_usage == (26 << 30)
        assert avail == (22 << 30) - (32 << 20)

        # Warmup/profiling replays inside compile_or_warm_up_model must NOT fire EPLB.
        assert worker.compile_or_warm_up_model() == "ok"
        assert calls == []

        # Real step: target + draft counts flush together once sample_tokens completes.
        mgr.run_fullgraph(SimpleNamespace(num_tokens=256, uniform_token_count=6))
        draft_mgr.run_fullgraph(SimpleNamespace(num_tokens=192))
        assert worker.sample_tokens(None) == "sampled"
        assert calls == [(256, 192)]

        # Static-P2P sizes (<=16 target / <=48 draft) and non-uniform target descriptors are ignored.
        mgr.run_fullgraph(SimpleNamespace(num_tokens=12, uniform_token_count=6))
        draft_mgr.run_fullgraph(SimpleNamespace(num_tokens=48))
        worker._flush_cq_online_eplb_step()
        mgr.run_fullgraph(SimpleNamespace(num_tokens=128, uniform_token_count=None))
        worker._flush_cq_online_eplb_step()
        assert calls == [(256, 192)]

        # Eager target + FULL draft advances window once on the same step.
        draft_mgr.run_fullgraph(SimpleNamespace(num_tokens=64))
        worker._flush_cq_online_eplb_step()
        assert calls == [(256, 192), (0, 64)]

        # Reload rejected while EPLB is active.
        with pytest.raises(RuntimeError, match="VLLM_ILU_DSV41_ONLINE_EPLB=0"):
            worker.reload_weights()

        # Shutdown clears registries and layer attributes cleanly.
        worker._shutdown_cq_online_eplb()
        assert fake_eplb._INITIALIZED is False
        assert fake_eplb._LAYERS == []
        assert fake_eplb._DRAFT_LAYERS == []
        assert not hasattr(fake_layer, "_eplb_meta")
        assert worker._cq_online_eplb_active is False


def test_worker_skips_eplb_on_tight_headroom_or_rank_disagreement(monkeypatch):
    from vllm.config.compilation import CUDAGraphMode
    import vllm.envs as envs
    from vllm_iluvatar.v1.worker import gpu_worker as gw_mod

    monkeypatch.setattr(envs, "VLLM_ILU_DSV41_PERF", True, raising=False)
    monkeypatch.setattr(envs, "VLLM_ENABLE_STARTUP_PLAN", False, raising=False)

    init_mock = Mock()
    fake_layer = SimpleNamespace(_eplb_meta="m")
    fake_eplb = ModuleType("vllm_iluvatar.models.deepseek_v41.perf.online_eplb")
    fake_eplb._LAYERS = [fake_layer]
    fake_eplb._DRAFT_LAYERS = []
    fake_eplb._INITIALIZED = False
    fake_eplb._group_registry_signature = lambda layers: 1
    fake_eplb.init_eplb_buffers = init_mock
    import vllm_iluvatar.models.deepseek_v41.perf as perf_pkg
    from dsv41_kernels.ivcore30 import ep_comm as cq_ep_comm

    vllm_cfg = _make_vllm_config(CUDAGraphMode.FULL_DECODE_ONLY)
    worker = object.__new__(gw_mod.IluWorker)
    worker.vllm_config = vllm_cfg
    worker.parallel_config = vllm_cfg.parallel_config
    worker.model_runner = SimpleNamespace(model_memory_usage=0)
    dp_grp = SimpleNamespace(world_size=16, cpu_group="cpu_pg")
    ep_grp = SimpleNamespace(
        device_communicator=SimpleNamespace(
            pynccl_comm=SimpleNamespace(disabled=False)
        )
    )
    prep_mock = _make_op_mock(6)

    with (
        patch.dict(
            sys.modules,
            {"vllm_iluvatar.models.deepseek_v41.perf.online_eplb": fake_eplb},
        ),
        patch.object(perf_pkg, "online_eplb", fake_eplb, create=True),
        patch.object(cq_ep_comm, "prepare_moe_eplb", prep_mock),
        patch("vllm.distributed.get_dp_group", return_value=dp_grp),
        patch("vllm.distributed.get_ep_group", return_value=ep_grp),
        patch.object(gw_mod.dist, "all_reduce"),
    ):
        # 512 MiB static budget is below the 1 GiB KV floor -> skipped cleanly.
        assert worker._init_cq_online_eplb(512 << 20) == 0
    init_mock.assert_not_called()
    assert fake_eplb._LAYERS == []
    assert not hasattr(fake_layer, "_eplb_meta")


def test_online_eplb_ignores_drain_tail_and_amortizes_periodic_rebalance():
    pytest.importorskip("dsv41_kernels.ivcore30")
    from vllm_iluvatar.models.deepseek_v41.perf import online_eplb

    online_eplb.reset_eplb_state()
    fake_layer = SimpleNamespace(
        _eplb_hist=torch.zeros((384,), dtype=torch.int32),
        _eplb_meta=torch.zeros((384,), dtype=torch.int32),
    )
    online_eplb._LAYERS.append(fake_layer)
    online_eplb._INITIALIZED = True
    online_eplb._DP_GROUP = SimpleNamespace(ranks=list(range(16)), cpu_group="cpu_pg")
    id_rep = [[e // 24] for e in range(384)]
    id_slots = [list(range(r * 24, (r + 1) * 24)) for r in range(16)]
    online_eplb._CUR_PLANS = [(id_rep, id_slots)]
    online_eplb._DRAFT_CUR_PLANS = []

    rebal_calls = []

    def _fake_rebal(layers, cur_plans, last_dist, last_ep_tokens, *args):
        force_check = args[7]
        rebal_cnt = args[9]
        rebal_calls.append((float(args[5]), bool(force_check), int(rebal_cnt)))
        return cur_plans, last_dist, float(args[5]), rebal_cnt + (1 if rebal_cnt == 0 else 0)

    def _fake_all_reduce(tensor, op=None, group=None):
        tensor.mul_(16)

    try:
        with (
            patch.object(online_eplb.dist, "all_reduce", side_effect=_fake_all_reduce),
            patch.object(online_eplb, "_maybe_rebalance_group", side_effect=_fake_rebal),
            patch.object(
                torch.cuda,
                "current_stream",
                return_value=SimpleNamespace(synchronize=lambda: None),
            ),
        ):
            # 16 full C160 steps (60 rows/rank -> 960 ep_tok) trigger initial rebalance once.
            for _ in range(16):
                online_eplb.on_eplb_replay(60, 50)
            assert rebal_calls == [(960.0, True, 0)]

            # Drain tail (6 rows/rank -> 96 ep_tok) must NOT overwrite regime or trigger rebalance.
            for _ in range(32):
                online_eplb.on_eplb_replay(6, 5)
            assert rebal_calls == [(960.0, True, 0)]
            assert online_eplb._REGIME_EP_TOKENS == 960

            # Returning to C160 (60 rows/rank -> 960 ep_tok) for 200 steps must NOT re-trigger regime rebalance.
            for _ in range(200):
                online_eplb.on_eplb_replay(60, 50)
            assert rebal_calls == [(960.0, True, 0)]
    finally:
        online_eplb.reset_eplb_state()
