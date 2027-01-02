# SPDX-License-Identifier: Apache-2.0
"""Unit tests for V4.1 CQ EP8/EP16 Target+Draft OnlineEPLB integration."""

from __future__ import annotations

from contextlib import nullcontext
from types import SimpleNamespace
from unittest.mock import Mock, patch

import pytest
import torch

from tests.conftest import requires_corex30


def _make_op_mock(
    arity: int, return_value=None, *, required: int | None = None
) -> Mock:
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


@requires_corex30
def test_prepare_eplb_packet_normalizes_transposed_and_detached_views():
    pytest.importorskip("dsv41_kernels.ivcore30")
    from vllm_iluvatar.models.deepseek_v41.perf.ivcore30.routed_experts import (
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


@requires_corex30
@pytest.mark.parametrize("prep_arity,grouped_arity", [(6, 10), (5, 9)])
def test_draft_packet_eplb_current_and_legacy_schemas(prep_arity, grouped_arity):
    pytest.importorskip("dsv41_kernels.ivcore30")
    from vllm_iluvatar.models.deepseek_v41.perf.ivcore30 import routed_experts as re_mod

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
        _eplb_w13=torch.empty(
            (eplb_slots, 9, 5120, 256), dtype=torch.int8, device="meta"
        ),
        _eplb_s13=torch.empty((eplb_slots, 4608), dtype=torch.float32, device="meta"),
        _eplb_w2=torch.empty(
            (eplb_slots, 10, 2304, 256), dtype=torch.int8, device="meta"
        ),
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


@requires_corex30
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

    from vllm_iluvatar.models.deepseek_v41.perf.ivcore30 import routed_experts as re_mod

    monkeypatch.setenv("VLLM_ILU_DSV41_ONLINE_EPLB", "1")
    monkeypatch.setitem(vars(envs), "VLLM_ILU_DSV41_PERF", True)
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
        patch.object(re_mod.IluMxfp4ToW4A8NNMoEMethod, "process_weights_after_loading"),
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


@requires_corex30
@pytest.mark.parametrize("p2p_ns_kind", ["missing", "five_required"])
def test_target_static_fallback_skips_missing_or_incompatible_prepare_moe_eplb(
    p2p_ns_kind,
):
    pytest.importorskip("dsv41_kernels.ivcore30")
    from vllm_iluvatar.models.deepseek_v41.perf.ivcore30 import routed_experts as re_mod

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


@requires_corex30
@pytest.mark.parametrize("capturing", [False, True])
def test_p2p_owner_path_gates_eplb_hist_by_graph_capture(capturing):
    pytest.importorskip("dsv41_kernels.ivcore30")
    from vllm_iluvatar.models.deepseek_v41.perf.ivcore30 import moe as moe_mod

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
    import vllm.envs as envs
    from vllm.config.compilation import CUDAGraphMode

    from vllm_iluvatar.models.deepseek_v41.perf.ivcore30 import cq_online_eplb_eligible

    monkeypatch.setenv("VLLM_ILU_DSV41_ONLINE_EPLB", "1")
    monkeypatch.setitem(vars(envs), "VLLM_ILU_DSV41_PERF", True)
    monkeypatch.setitem(vars(envs), "VLLM_ENABLE_STARTUP_PLAN", False)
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
    monkeypatch.setenv("VLLM_ILU_DSV41_ONLINE_EPLB", "1")

    monkeypatch.setattr(envs, "VLLM_ENABLE_STARTUP_PLAN", True, raising=False)
    assert not cq_online_eplb_eligible(
        _make_vllm_config(CUDAGraphMode.FULL_DECODE_ONLY)
    )


def _mock_eplb_worker(monkeypatch, *, layers, draft_layers, world_size=16):
    from dsv41_kernels.ivcore30 import ep_comm
    from vllm import envs
    from vllm.config.compilation import CUDAGraphMode

    from vllm_iluvatar.models.deepseek_v41.perf.ivcore30 import ep_p2p, online_eplb
    from vllm_iluvatar.v1.worker import gpu_worker

    monkeypatch.setitem(vars(envs), "VLLM_ILU_DSV41_PERF", True)
    monkeypatch.setitem(vars(envs), "VLLM_ENABLE_STARTUP_PLAN", False)
    monkeypatch.setattr(envs, "VLLM_ILU_FLASH_ATTN_QUANT_TYPE", "", raising=False)
    monkeypatch.setattr(envs, "VLLM_ILU_MLA_ATTN_QUANT_TYPE", "", raising=False)
    monkeypatch.setattr(ep_comm, "prepare_moe_eplb", _make_op_mock(6))
    monkeypatch.setattr(online_eplb, "_LAYERS", layers)
    monkeypatch.setattr(online_eplb, "_DRAFT_LAYERS", draft_layers)
    monkeypatch.setattr(online_eplb, "_INITIALIZED", False)
    monkeypatch.setattr(online_eplb, "_DP_GROUP", None)
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
    monkeypatch.setattr(
        ep_p2p,
        "cached_context",
        lambda group, experts, k: (
            object() if (experts, k) in {(24, 6), (8, 3)} else None
        ),
    )

    dp_group = SimpleNamespace(world_size=world_size, cpu_group=object())
    ep_group = SimpleNamespace(
        device_communicator=SimpleNamespace(pynccl_comm=SimpleNamespace(disabled=False))
    )
    monkeypatch.setattr("vllm.distributed.get_dp_group", lambda: dp_group)
    monkeypatch.setattr("vllm.distributed.get_ep_group", lambda: ep_group)
    worker = object.__new__(gpu_worker.IluWorker)
    worker.vllm_config = _make_vllm_config(CUDAGraphMode.FULL_DECODE_ONLY)
    worker.parallel_config = worker.vllm_config.parallel_config
    worker.parallel_config.data_parallel_size = world_size
    worker.use_v2_model_runner = True
    worker._cq_worker_state = online_eplb.CQWorkerState(worker.vllm_config)
    return worker, dp_group


def test_worker_eplb_lifecycle_kv_deduction_replay_and_shutdown(
    monkeypatch, require_dsv41_kernels
):
    from vllm.v1.worker.gpu_worker import Worker

    from vllm_iluvatar.models.deepseek_v41.perf.ivcore30 import ep_p2p, online_eplb
    from vllm_iluvatar.v1.worker import gpu_worker

    calls = []
    mem_usage = [20 << 30]
    fake_layer = SimpleNamespace(_eplb_w13="w13", _eplb_meta="meta", _eplb_hist="hist")
    monkeypatch.setenv("VLLM_ILU_DSV41_ONLINE_EPLB", "1")
    worker, group = _mock_eplb_worker(
        monkeypatch, layers=[fake_layer], draft_layers=[SimpleNamespace()]
    )
    monkeypatch.setattr(online_eplb.dist, "all_reduce", Mock())
    monkeypatch.setattr(
        online_eplb,
        "on_eplb_replay",
        lambda target, draft: calls.append((target, draft)),
    )
    close_contexts = Mock()
    monkeypatch.setattr(ep_p2p, "close_group_contexts", close_contexts)

    def init(group):
        mem_usage[0] += 6 << 30
        online_eplb._INITIALIZED = True
        online_eplb._DP_GROUP = group

    monkeypatch.setattr(online_eplb, "init_eplb_buffers", init)
    monkeypatch.setattr(
        "vllm.utils.mem_utils.DeviceMemoryProfiler.current_memory_usage",
        lambda self: mem_usage[0],
    )

    class GraphManager:
        _capture_mem_samples = None
        _graphs_captured = True

        def run_fullgraph(self, desc):
            return desc.num_tokens

    target = GraphManager()
    draft = GraphManager()
    original_draft = Mock(return_value="draft")
    draft.run_fullgraph = original_draft
    target_desc = SimpleNamespace(num_tokens=256, uniform_token_count=6)
    draft_desc = SimpleNamespace(num_tokens=192)

    class FakeRunner(SimpleNamespace):
        pass

    worker.available_kv_cache_memory_bytes = 0
    worker.model_runner = FakeRunner(
        model=torch.nn.Module(),
        model_memory_usage=20 << 30,
        cudagraph_manager=target,
        speculator=SimpleNamespace(query_cudagraph_manager=draft),
        execute_model_state=None,
        _dummy_run=lambda *a, **k: target.run_fullgraph(target_desc),
    )
    worker._get_onchip_checker = lambda: Mock()
    worker._get_hbm_ecc_monitor = lambda: Mock()
    worker._configure_eager_pp_exchange = lambda: None
    worker._eager_pp_direct_input_supported = lambda: False
    monkeypatch.setattr(Worker, "determine_available_memory", lambda self: 28 << 30)
    monkeypatch.setattr(
        Worker,
        "compile_or_warm_up_model",
        lambda self: target.run_fullgraph(target_desc),
    )
    monkeypatch.setattr(
        "vllm_iluvatar.models.deepseek_v41.compressed_kv.main_kv_format", lambda: None
    )
    monkeypatch.setattr(
        "vllm_iluvatar.models.deepseek_v41.indexer_kv.indexer_kv_layout", lambda: None
    )
    monkeypatch.setattr(
        gpu_worker.current_platform, "device_id_to_physical_device_id", lambda i: 0
    )

    def sample(self, grammar):
        assert draft.run_fullgraph(draft_desc) == "draft"
        return "sampled"

    monkeypatch.setattr(Worker, "sample_tokens", sample)
    monkeypatch.setattr(Worker, "shutdown", lambda self: None)

    available = (22 << 30) - (32 << 20)
    assert worker.determine_available_memory() == available
    assert worker.available_kv_cache_memory_bytes == available
    assert worker.model_runner.model_memory_usage == 26 << 30
    assert worker.compile_or_warm_up_model() == 256
    assert calls == []

    # A deferred model step keeps Target rows until Draft sampling completes.
    schedule = SimpleNamespace(total_num_scheduled_tokens=256)

    def execute(self, output):
        assert target.run_fullgraph(target_desc) == 256
        return None

    monkeypatch.setattr(Worker, "execute_model", execute)
    assert worker.execute_model(schedule) is None
    assert calls == []
    assert worker.sample_tokens(None) == "sampled"
    assert calls == [(256, 192)]
    worker._cq_replay.finish_step()
    assert calls == [(256, 192)]

    monkeypatch.setattr(
        Worker, "execute_model", lambda self, _: target.run_fullgraph(target_desc)
    )
    assert worker.execute_model(schedule) == 256
    assert calls == [(256, 192), (256, 0)]
    monkeypatch.setattr(
        gpu_worker, "_poll_kv_connector_output_after_dummy", lambda _: "dummy"
    )
    assert worker.execute_dummy_batch() == "dummy"
    assert calls == [(256, 192), (256, 0), (256, 0)]

    target.run_fullgraph(SimpleNamespace(num_tokens=12, uniform_token_count=6))
    target.run_fullgraph(SimpleNamespace(num_tokens=128, uniform_token_count=None))
    draft.run_fullgraph(SimpleNamespace(num_tokens=48))
    worker._cq_replay.finish_step()
    assert calls == [(256, 192), (256, 0), (256, 0)]
    draft.run_fullgraph(SimpleNamespace(num_tokens=64))
    worker._cq_replay.finish_step()
    assert calls[-1] == (0, 64)

    with pytest.raises(RuntimeError, match="VLLM_ILU_DSV41_ONLINE_EPLB=0"):
        worker.reload_weights()
    worker.shutdown()
    close_contexts.assert_called_once_with(group, 0)
    assert not online_eplb._INITIALIZED
    assert not hasattr(fake_layer, "_eplb_meta")
    assert not online_eplb._LAYERS
    assert not online_eplb._DRAFT_LAYERS
    assert "run_fullgraph" not in vars(target)
    assert draft.run_fullgraph is original_draft
    assert worker._cq_worker_state is worker._cq_replay is None


@pytest.mark.parametrize("rank_disagrees", [False, True])
def test_worker_skips_eplb_on_tight_headroom_or_rank_disagreement(
    monkeypatch, rank_disagrees, require_dsv41_kernels
):
    from vllm_iluvatar.models.deepseek_v41.perf.ivcore30 import online_eplb

    fake_layer = SimpleNamespace(_eplb_meta="m")
    monkeypatch.setenv("VLLM_ILU_DSV41_ONLINE_EPLB", "1")
    worker, group = _mock_eplb_worker(monkeypatch, layers=[fake_layer], draft_layers=[])
    init = Mock()
    monkeypatch.setattr(online_eplb, "init_eplb_buffers", init)

    def agree(ready, *, op, group):
        assert int(ready.item()) == int(rank_disagrees)
        ready.zero_()

    reduce = Mock(side_effect=agree)
    monkeypatch.setattr(online_eplb.dist, "all_reduce", reduce)
    budget = 28 << 30 if rank_disagrees else 512 << 20
    runner = SimpleNamespace(
        cudagraph_manager=SimpleNamespace(run_fullgraph=lambda desc: None)
    )
    assert worker._cq_worker_state.reserve_memory(runner, budget) == 0
    reduce.assert_called_once()
    assert reduce.call_args.kwargs["group"] is group.cpu_group
    assert reduce.call_args.kwargs["op"] == online_eplb.dist.ReduceOp.MIN
    init.assert_not_called()
    assert online_eplb._LAYERS == []
    assert not hasattr(fake_layer, "_eplb_meta")


@requires_corex30
def test_online_eplb_ignores_drain_tail_and_amortizes_periodic_rebalance():
    pytest.importorskip("dsv41_kernels.ivcore30")
    from vllm_iluvatar.models.deepseek_v41.perf.ivcore30 import online_eplb

    online_eplb.reset_eplb_state()
    fake_layer = SimpleNamespace(
        _eplb_hist=torch.zeros((384,), dtype=torch.int32),
        _eplb_meta=torch.zeros((384,), dtype=torch.int32),
    )
    online_eplb._LAYERS.append(fake_layer)
    online_eplb._INITIALIZED = True
    online_eplb._STAGE_I32 = torch.empty(0)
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
        return (
            cur_plans,
            last_dist,
            float(args[5]),
            rebal_cnt + (1 if rebal_cnt == 0 else 0),
        )

    def _fake_all_reduce(tensor, op=None, group=None):
        tensor.mul_(16)

    try:
        with (
            patch.object(online_eplb.dist, "all_reduce", side_effect=_fake_all_reduce),
            patch.object(
                online_eplb, "_maybe_rebalance_group", side_effect=_fake_rebal
            ),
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
            for _ in range(1040):
                fake_layer._eplb_hist.add_(1)
                online_eplb.on_eplb_replay(16, 17)
            assert online_eplb._STEPS_SINCE_EVAL < 512
            assert fake_layer._eplb_hist.max() < 512
            assert rebal_calls == [(960.0, True, 0)]
            assert online_eplb._REGIME_EP_TOKENS == 960

            # Returning to C160 (60 rows/rank -> 960 ep_tok) for 200 steps must NOT re-trigger regime rebalance.
            for _ in range(200):
                online_eplb.on_eplb_replay(60, 50)
            assert fake_layer._eplb_hist.max() == 0
            assert rebal_calls == [(960.0, True, 0)]
    finally:
        online_eplb.reset_eplb_state()


def test_varlen_target_reserves_only_draft_replicas(monkeypatch, require_dsv41_kernels):
    from vllm_iluvatar.models.deepseek_v41.perf.ivcore30 import online_eplb

    draft_layer = SimpleNamespace()
    monkeypatch.setenv("VLLM_ILU_DSV41_ONLINE_EPLB", "1")
    worker, group = _mock_eplb_worker(
        monkeypatch, layers=[object()], draft_layers=[draft_layer]
    )
    monkeypatch.setattr(online_eplb.dist, "all_reduce", Mock())
    monkeypatch.setattr(
        "vllm.utils.mem_utils.DeviceMemoryProfiler.current_memory_usage", lambda self: 0
    )
    draft = SimpleNamespace(run_fullgraph=lambda desc: None)
    target = SimpleNamespace(varlen_decode=True, run_fullgraph=lambda desc: None)
    runner = SimpleNamespace(
        cudagraph_manager=target,
        speculator=SimpleNamespace(query_cudagraph_manager=draft),
    )

    def init(owner):
        assert owner is group
        assert online_eplb._LAYERS == []
        assert [draft_layer] == online_eplb._DRAFT_LAYERS
        online_eplb._INITIALIZED = True

    monkeypatch.setattr(online_eplb, "init_eplb_buffers", init)
    state = worker._cq_worker_state
    assert state.reserve_memory(runner, 8 << 30) == 16 << 20
    assert state.install_replay_hooks(runner) is state
    assert [manager for manager, _, _ in state._hooks] == [draft]


@pytest.mark.parametrize("fault", ["second_layer", "pynccl"])
@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires a CQ GPU")
def test_failed_eplb_initialization_restores_compact_weights(
    monkeypatch, require_dsv41_kernels, fault
):
    from vllm_iluvatar.models.deepseek_v41.perf.ivcore30 import online_eplb

    class DraftLayer(torch.nn.Module):
        def __init__(self, index):
            super().__init__()
            self.prefix = f"draft.{index}"
            self.w13_weight = torch.nn.Parameter(
                torch.full(
                    (8, 9, 5120, 256), 3 + index, dtype=torch.int8, device="cuda"
                ),
                requires_grad=False,
            )
            self.w13_weight_scale = torch.nn.Parameter(
                torch.full((8, 4608), 0.25, device="cuda"), requires_grad=False
            )
            self.w2_weight = torch.nn.Parameter(
                torch.full(
                    (8, 10, 2304, 256), 7 - index, dtype=torch.int8, device="cuda"
                ),
                requires_grad=False,
            )
            self.w2_weight_scale = torch.nn.Parameter(
                torch.full((8, 5120), 0.125, device="cuda"), requires_grad=False
            )

    layers = [DraftLayer(0), DraftLayer(1)]
    group = SimpleNamespace(world_size=16, rank_in_group=0, cpu_group=object())
    monkeypatch.setattr(online_eplb, "_DRAFT_LAYERS", layers.copy())
    monkeypatch.setattr(online_eplb, "_LAYERS", [])
    monkeypatch.setattr(online_eplb.dist, "all_reduce", Mock())
    all_reduce_calls = 0

    def all_reduce(_):
        nonlocal all_reduce_calls
        all_reduce_calls += 1
        raise RuntimeError("injected")

    pynccl = SimpleNamespace(disabled=False, all_reduce=all_reduce)
    monkeypatch.setattr(
        "vllm.distributed.get_ep_group",
        lambda: SimpleNamespace(
            device_communicator=SimpleNamespace(pynccl_comm=pynccl)
        ),
    )
    allocate = online_eplb._allocate_eplb_layer

    def allocate_or_fail(layer, *args):
        if fault == "second_layer" and layer is layers[1]:
            raise torch.OutOfMemoryError("injected")
        return allocate(layer, *args)

    monkeypatch.setattr(online_eplb, "_allocate_eplb_layer", allocate_or_fail)
    before = torch.cuda.memory_allocated()
    online_eplb.init_eplb_buffers(group)
    assert torch.cuda.memory_allocated() <= before
    assert not online_eplb._INITIALIZED
    assert online_eplb._DP_GROUP is online_eplb._STAGE_I32 is None
    assert online_eplb._DRAFT_LAYERS == []
    assert all_reduce_calls == int(fault == "pynccl")
    for i, layer in enumerate(layers):
        assert not any(name.startswith("_eplb") for name in vars(layer))
        for weight, value in (
            (layer.w13_weight, 3 + i),
            (layer.w2_weight, 7 - i),
            (layer.w13_weight_scale, 0.25),
            (layer.w2_weight_scale, 0.125),
        ):
            assert weight.untyped_storage().nbytes() == weight.nbytes
            assert torch.all(weight == value)


def test_histogram_reads_unsigned_counter(monkeypatch, require_dsv41_kernels):
    from vllm_iluvatar.models.deepseek_v41.perf.ivcore30 import online_eplb

    layer = SimpleNamespace(_eplb_hist=torch.tensor([-1, -(2**31)], dtype=torch.int32))
    monkeypatch.setattr(online_eplb, "_MY_RANK", 0)
    monkeypatch.setattr(
        online_eplb, "_DP_GROUP", SimpleNamespace(ranks=[0], cpu_group=object())
    )

    class StopAfterBroadcast(Exception):
        pass

    def inspect(tensor, **_kwargs):
        assert tensor.tolist() == [2**32 - 1, 2**31]
        raise StopAfterBroadcast

    monkeypatch.setattr(online_eplb.dist, "broadcast", inspect)
    with pytest.raises(StopAfterBroadcast):
        online_eplb._maybe_rebalance_group(
            [layer], [], None, 0, 2, 6, 24, 32, 1, 0, 0, False, "target", 0
        )


def test_ep8_online_eplb_eligibility_and_table_build(monkeypatch):
    import numpy as np
    import vllm.envs as envs
    from vllm.config.compilation import CUDAGraphMode

    from vllm_iluvatar.models.deepseek_v41.perf.ivcore30 import (
        cq_online_eplb_eligible,
        online_eplb,
    )

    monkeypatch.setitem(vars(envs), "VLLM_ILU_DSV41_PERF", True)
    monkeypatch.setitem(vars(envs), "VLLM_ENABLE_STARTUP_PLAN", False)
    monkeypatch.delenv("VLLM_ILU_DSV41_ONLINE_EPLB", raising=False)
    monkeypatch.delenv("VLLM_ILU_DSV41_EPLB_EXTRA_SLOTS", raising=False)

    cfg_dp8 = _make_vllm_config(CUDAGraphMode.FULL_DECODE_ONLY)
    cfg_dp8.parallel_config.data_parallel_size = 8
    assert not cq_online_eplb_eligible(cfg_dp8)
    monkeypatch.setenv("VLLM_ILU_DSV41_ONLINE_EPLB", "1")
    assert cq_online_eplb_eligible(cfg_dp8)

    cfg_dp4 = _make_vllm_config(CUDAGraphMode.FULL_DECODE_ONLY)
    cfg_dp4.parallel_config.data_parallel_size = 4
    assert not cq_online_eplb_eligible(cfg_dp4)

    assert online_eplb._eplb_extra_slots(8) == 4
    assert online_eplb._eplb_extra_slots(16) == 8
    monkeypatch.setenv("VLLM_ILU_DSV41_EPLB_EXTRA_SLOTS", "2")
    assert online_eplb._eplb_extra_slots(8) == 2
    monkeypatch.setenv("VLLM_ILU_DSV41_EPLB_EXTRA_SLOTS", "99")
    assert online_eplb._eplb_extra_slots(8) == 63 - 48
    monkeypatch.delenv("VLLM_ILU_DSV41_EPLB_EXTRA_SLOTS", raising=False)

    # Target EP8: 384 experts, 48 perm + 4 extra = 52 slots/rank (<= 63)
    counts = np.full((384,), 5, dtype=np.int64)
    counts[:4] = 800
    replicas, rank_slots, metas, max_c = online_eplb.build_eplb_tables(
        counts,
        total_sampled_tokens=1000,
        target_ep_tokens=512.0,
        perm_per_rank=48,
        slots_per_rank=52,
        meta_width=384,
    )
    assert len(rank_slots) == 8
    assert metas.shape == (8, 384)
    assert all(len(s) <= 52 for s in rank_slots)
    assert any(len(replicas[e]) > 1 for e in range(4))
    for r in range(8):
        assert rank_slots[r][:48] == list(range(r * 48, (r + 1) * 48))

    # Draft EP8: 128 experts, 16 perm + 4 extra = 20 slots/rank
    d_counts = np.full((128,), 5, dtype=np.int64)
    d_counts[:2] = 600
    d_rep, d_slots, d_metas, _ = online_eplb.build_eplb_tables(
        d_counts,
        total_sampled_tokens=1000,
        target_ep_tokens=256.0,
        perm_per_rank=16,
        slots_per_rank=20,
        meta_width=384,
    )
    assert len(d_slots) == 8
    assert d_metas.shape == (8, 384)
    assert all(len(s) <= 20 for s in d_slots)
    assert any(len(d_rep[e]) > 1 for e in range(2))


@requires_corex30
@pytest.mark.parametrize(
    "top_k,global_experts,local_experts,expect_registered",
    [
        (6, 384, 48, True),
        (3, 128, 16, True),
    ],
)
def test_ep8_process_weights_registers_online_eplb(
    monkeypatch, top_k, global_experts, local_experts, expect_registered
):
    pytest.importorskip("dsv41_kernels.ivcore30")
    import vllm.envs as envs
    from vllm.config.compilation import CUDAGraphMode

    from vllm_iluvatar.models.deepseek_v41.perf.ivcore30 import routed_experts as re_mod

    monkeypatch.setitem(vars(envs), "VLLM_ILU_DSV41_PERF", True)
    vllm_cfg = _make_vllm_config(CUDAGraphMode.FULL_DECODE_ONLY)
    vllm_cfg.parallel_config.data_parallel_size = 8
    monkeypatch.setenv("VLLM_ILU_DSV41_ONLINE_EPLB", "1")

    registered = []
    fake_eplb = SimpleNamespace(register_layer=lambda layer: registered.append(layer))

    class _CudaMarkedMetaParam(torch.nn.Parameter):
        @property
        def is_cuda(self) -> bool:
            return True

    layer = torch.nn.Module()
    layer.layer_name = "test_moe_ep8"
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
        patch.object(re_mod.IluMxfp4ToW4A8NNMoEMethod, "process_weights_after_loading"),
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


def test_replica_slot_disagreement_precedes_allocation(monkeypatch):
    from vllm_iluvatar.models.deepseek_v41.perf.ivcore30 import online_eplb as eplb

    monkeypatch.setattr(eplb, "_INITIALIZED", False)
    monkeypatch.setattr(eplb, "_LAYERS", [SimpleNamespace(local_num_experts=48)])
    monkeypatch.setattr(eplb, "_DRAFT_LAYERS", [])
    monkeypatch.setattr(eplb, "_group_registry_signature", lambda layers: 17)

    def reduce(tensor, *, op, group):
        if op == eplb.dist.ReduceOp.MAX:
            tensor[-1] += 1

    monkeypatch.setattr(eplb.dist, "all_reduce", reduce)
    eplb.init_eplb_buffers(SimpleNamespace(world_size=8, cpu_group=object()))
    assert not eplb._INITIALIZED and not eplb._LAYERS


@pytest.mark.parametrize(
    "value", [None, "", "0", " 0 ", "false", "off", "1", "true", "on"]
)
def test_online_eplb_switch(monkeypatch, value):
    from vllm import envs
    from vllm.config.compilation import CUDAGraphMode

    from vllm_iluvatar.models.deepseek_v41.perf.ivcore30 import cq_online_eplb_eligible

    monkeypatch.setitem(vars(envs), "VLLM_ILU_DSV41_PERF", True)
    monkeypatch.setitem(vars(envs), "VLLM_ENABLE_STARTUP_PLAN", False)
    name = "VLLM_ILU_DSV41_ONLINE_EPLB"
    if value is None:
        monkeypatch.delenv(name, raising=False)
    else:
        monkeypatch.setenv(name, value)
    cfg = _make_vllm_config(CUDAGraphMode.FULL_DECODE_ONLY)
    explicit = value in ("1", "true", "on")
    assert cq_online_eplb_eligible(cfg) == explicit
    cfg.parallel_config.data_parallel_size = 8
    assert cq_online_eplb_eligible(cfg) == explicit


@pytest.mark.parametrize("world_size", [8, 16])
def test_default_keeps_worker_reload(monkeypatch, require_dsv41_kernels, world_size):
    from vllm.v1.worker.gpu_worker import Worker

    from vllm_iluvatar.models.deepseek_v41.perf.ivcore30 import online_eplb

    monkeypatch.delenv("VLLM_ILU_DSV41_ONLINE_EPLB", raising=False)
    worker, _ = _mock_eplb_worker(
        monkeypatch, layers=[], draft_layers=[], world_size=world_size
    )
    vote = Mock()
    monkeypatch.setattr(online_eplb.dist, "all_reduce", vote)
    state = worker._cq_worker_state
    monkeypatch.setattr(
        state, "_reservation", Mock(side_effect=AssertionError("disabled"))
    )
    assert state.reserve_memory(SimpleNamespace(), 16 << 30) == 0
    assert vote.call_count == 1 and vote.call_args.args[0].item() == 0
    reload = Mock()
    monkeypatch.setattr(Worker, "reload_weights", reload)
    monkeypatch.setattr(worker, "get_model", lambda: None)
    worker.reload_weights()
    reload.assert_called_once()


@pytest.mark.parametrize(
    "target,draft,p2p,expected",
    [
        (None, None, None, (False, False)),
        (40, 0, "direct", (False, False)),
        (47, 39, None, (False, False)),
        (48, 39, None, (True, False)),
        (47, 40, None, (False, True)),
        (48, 40, None, (True, True)),
        (48, 40, "direct", (True, True)),
        (192, 192, "relay", (False, False)),
        (193, 192, "relay", (True, False)),
        (192, 193, "relay", (False, True)),
        (513, 257, None, (False, False)),
    ],
)
def test_ep8_reserves_only_reachable_graphs(
    monkeypatch, require_dsv41_kernels, target, draft, p2p, expected
):
    from vllm.config.compilation import CUDAGraphMode

    from vllm_iluvatar.models.deepseek_v41.perf.ivcore30 import ep_p2p, online_eplb

    monkeypatch.setenv("VLLM_ILU_DSV41_ONLINE_EPLB", "1")
    worker, group = _mock_eplb_worker(
        monkeypatch,
        layers=[SimpleNamespace()],
        draft_layers=[SimpleNamespace()],
        world_size=8,
    )
    ctx_obj = (
        SimpleNamespace(relay_profile="vote6" if p2p == "relay" else "")
        if p2p
        else None
    )
    monkeypatch.setattr(ep_p2p, "cached_context", lambda *args: ctx_obj)
    monkeypatch.setattr(online_eplb.dist, "all_reduce", Mock())
    monkeypatch.setattr(
        "vllm.utils.mem_utils.DeviceMemoryProfiler.current_memory_usage", lambda self: 0
    )

    def manager(rows):
        if rows is None:
            return SimpleNamespace(run_fullgraph=Mock())
        desc = SimpleNamespace(num_tokens=rows, uniform_token_count=4)
        return SimpleNamespace(
            run_fullgraph=Mock(), _capture_descs={CUDAGraphMode.FULL: [desc]}
        )

    runner = SimpleNamespace(
        cudagraph_manager=manager(target),
        speculator=SimpleNamespace(query_cudagraph_manager=manager(draft)),
        initialize_kv_cache=Mock(),
    )
    # A configured size alone does not imply that either manager can replay it.
    worker.vllm_config.compilation_config.cudagraph_capture_sizes = [256]
    state = worker._cq_worker_state
    with state.observe_profile_graphs(runner):
        runner.initialize_kv_cache()
    runner.cudagraph_manager = runner.speculator = None

    def init(owner):
        assert group is owner
        assert (bool(online_eplb._LAYERS), bool(online_eplb._DRAFT_LAYERS)) == expected
        online_eplb._INITIALIZED = True

    init_mock = Mock(side_effect=init)
    monkeypatch.setattr(online_eplb, "init_eplb_buffers", init_mock)
    assert state.reserve_memory(runner, 16 << 30) == sum(expected) * (16 << 20)
    assert init_mock.call_count == int(any(expected))
    assert state.active == any(expected)


@pytest.mark.parametrize("has_direct", [True, False])
def test_ep8_target_eplb_tracks_relay_fallback_rows_consistently(
    monkeypatch, require_dsv41_kernels, has_direct
):
    from vllm.config.compilation import CUDAGraphMode

    from vllm_iluvatar.models.deepseek_v41.perf.ivcore30 import ep_p2p, online_eplb

    monkeypatch.setenv("VLLM_ILU_DSV41_ONLINE_EPLB", "1")
    monkeypatch.setenv("VLLM_ILU_DSV41_EP_SWAP", "0")
    layer = SimpleNamespace(
        top_k=6,
        global_num_experts=384,
        local_num_experts=48,
        w13_input_scale=None,
        w2_weight=torch.empty((48, 10, 2304, 256), dtype=torch.int8, device="meta"),
    )
    worker, group = _mock_eplb_worker(
        monkeypatch,
        layers=[layer],
        draft_layers=[],
        world_size=8,
    )
    relay_ctx = SimpleNamespace(
        relay_profile="vote6",
        direct=SimpleNamespace(relay_profile="") if has_direct else None,
        close=Mock(),
    )
    monkeypatch.setattr(ep_p2p, "cached_context", lambda *args: relay_ctx)
    monkeypatch.setattr(ep_p2p, "_relay_profile", lambda ws: "vote6")
    monkeypatch.setattr(online_eplb.dist, "all_reduce", Mock())
    monkeypatch.setattr(
        "vllm.utils.mem_utils.DeviceMemoryProfiler.current_memory_usage", lambda self: 0
    )

    descs = [
        SimpleNamespace(num_tokens=rows, uniform_token_count=rows)
        for rows in (24, 96, 240)
    ]
    target_mgr = SimpleNamespace(
        run_fullgraph=lambda desc: desc.num_tokens,
        _capture_descs={CUDAGraphMode.FULL: descs},
        _capture_mem_samples=None,
        _graphs_captured=True,
    )
    runner = SimpleNamespace(
        cudagraph_manager=target_mgr,
        speculator=None,
        initialize_kv_cache=Mock(),
    )

    state = worker._cq_worker_state
    with state.observe_profile_graphs(runner):
        runner.initialize_kv_cache()

    def fake_init(owner):
        assert owner is group
        layer._eplb_meta = torch.zeros((384,), dtype=torch.int32)
        online_eplb._INITIALIZED = True

    monkeypatch.setattr(online_eplb, "init_eplb_buffers", fake_init)
    assert state.reserve_memory(runner, 16 << 30) == (16 << 20)
    assert state.active is True
    assert state._target_range == ((24 if has_direct else 0), 512)

    # Once _eplb_meta is installed, 96-row Target graphs are rejected from relay
    # P2P and fall back to AGRS + prepare_moe_eplb (recording into _eplb_hist).
    monkeypatch.setattr("vllm.distributed.get_dp_group", lambda: group)
    monkeypatch.setattr(ep_p2p, "_STATES", {(group.cpu_group, 0, 48, 6): relay_ctx})
    moe_runner = SimpleNamespace(
        router=SimpleNamespace(top_k=6, capture_fn=None),
        moe_config=SimpleNamespace(
            moe_parallel_config=SimpleNamespace(enable_eplb=False)
        ),
        routed_experts=layer,
        _quant_method=None,
    )
    pkt_96 = torch.zeros((96, 5184), dtype=torch.int8)
    assert (
        ep_p2p.try_run_ep_p2p_moe(moe_runner, pkt_96, None, None, False, [96] * 8)
        is None
    )

    # Replay hooks must account for both 96 and 240 (and 24 iff direct P2P is absent).
    replays = []
    monkeypatch.setattr(
        online_eplb, "on_eplb_replay", lambda t, d: replays.append((t, d))
    )
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
    assert state.install_replay_hooks(runner) is state
    for desc in (descs[1], descs[2], descs[0], descs[1], descs[2]):
        state.clear_step()
        target_mgr.run_fullgraph(desc)
        state.finish_step()
    expected_replays = (
        [(96, 0), (240, 0), (96, 0), (240, 0)]
        if has_direct
        else [(96, 0), (240, 0), (24, 0), (96, 0), (240, 0)]
    )
    assert replays == expected_replays
    state.close()


@pytest.mark.parametrize("has_direct", [True, False])
def test_ep8_draft_eplb_tracks_small_agrs_fallback_without_direct(
    monkeypatch, require_dsv41_kernels, has_direct
):
    from vllm.config.compilation import CUDAGraphMode

    from vllm_iluvatar.models.deepseek_v41.perf.ivcore30 import ep_p2p, online_eplb

    monkeypatch.setenv("VLLM_ILU_DSV41_ONLINE_EPLB", "1")
    monkeypatch.setenv("VLLM_ILU_DSV41_EP_SWAP", "0")
    draft_layer = SimpleNamespace(
        top_k=3,
        global_num_experts=128,
        local_num_experts=16,
        swiglu_limit=10,
        w13_input_scale=None,
        w13_weight=torch.empty((16, 9, 5120, 256), dtype=torch.int8, device="meta"),
        w2_weight=torch.empty((16, 10, 2304, 256), dtype=torch.int8, device="meta"),
    )
    worker, group = _mock_eplb_worker(
        monkeypatch,
        layers=[],
        draft_layers=[draft_layer],
        world_size=8,
    )
    relay_ctx = SimpleNamespace(
        relay_profile="vote6",
        direct=SimpleNamespace(relay_profile="") if has_direct else None,
        close=Mock(),
    )
    monkeypatch.setattr(ep_p2p, "cached_context", lambda *args: relay_ctx)
    monkeypatch.setattr(ep_p2p, "_relay_profile", lambda ws: "vote6")
    monkeypatch.setattr(online_eplb.dist, "all_reduce", Mock())
    monkeypatch.setattr(
        "vllm.utils.mem_utils.DeviceMemoryProfiler.current_memory_usage", lambda self: 0
    )

    descs = [SimpleNamespace(num_tokens=rows) for rows in (20, 100, 200)]
    draft_mgr = SimpleNamespace(
        run_fullgraph=lambda desc: desc.num_tokens,
        _capture_descs={CUDAGraphMode.FULL: descs},
        _capture_mem_samples=None,
        _graphs_captured=True,
    )
    runner = SimpleNamespace(
        cudagraph_manager=None,
        speculator=SimpleNamespace(query_cudagraph_manager=draft_mgr),
        initialize_kv_cache=Mock(),
    )

    state = worker._cq_worker_state
    with state.observe_profile_graphs(runner):
        runner.initialize_kv_cache()

    def fake_init(owner):
        assert owner is group
        draft_layer._eplb_meta = torch.zeros((384,), dtype=torch.int32)
        online_eplb._INITIALIZED = True

    monkeypatch.setattr(online_eplb, "init_eplb_buffers", fake_init)
    assert state.reserve_memory(runner, 16 << 30) == (16 << 20)
    assert state.active is True
    assert state._draft_range == ((192, 256) if has_direct else ((0, 20), (192, 256)))

    # Without direct context, 20-row Draft graphs fall back to AGRS (_draft_packet).
    monkeypatch.setattr("vllm.distributed.get_dp_group", lambda: group)
    monkeypatch.setattr(ep_p2p, "_STATES", {(group.cpu_group, 0, 16, 3): relay_ctx})
    moe_runner = SimpleNamespace(
        router=SimpleNamespace(top_k=3, capture_fn=None),
        moe_config=SimpleNamespace(
            moe_parallel_config=SimpleNamespace(enable_eplb=False)
        ),
        routed_experts=draft_layer,
        _quant_method=None,
    )
    if not has_direct:
        pkt_20 = torch.zeros((20, 5184), dtype=torch.int8)
        assert (
            ep_p2p.try_run_ep_p2p_moe(moe_runner, pkt_20, None, None, False, [20] * 8)
            is None
        )

    replays = []
    monkeypatch.setattr(
        online_eplb, "on_eplb_replay", lambda t, d: replays.append((t, d))
    )
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
    assert state.install_replay_hooks(runner) is state
    for desc in (descs[0], descs[1], descs[2], descs[0], descs[1], descs[2]):
        state.clear_step()
        draft_mgr.run_fullgraph(desc)
        state.finish_step()
    expected = (
        [(0, 200), (0, 200)] if has_direct else [(0, 20), (0, 200), (0, 20), (0, 200)]
    )
    assert replays == expected
    state.close()


def _single_rank_veto(rank, path):
    import os
    from datetime import timedelta

    import torch.distributed as dist
    from vllm import envs
    from vllm.config.compilation import CUDAGraphMode

    from vllm_iluvatar.models.deepseek_v41.perf.ivcore30 import online_eplb

    dist.init_process_group(
        "gloo", init_method=path, rank=rank, world_size=8, timeout=timedelta(seconds=30)
    )
    try:
        cfg = _make_vllm_config(CUDAGraphMode.FULL_DECODE_ONLY)
        cfg.parallel_config.data_parallel_size = 8
        group = SimpleNamespace(world_size=8, cpu_group=dist.group.WORLD)
        with (
            patch.dict(
                vars(envs), VLLM_ILU_DSV41_PERF=True, VLLM_ENABLE_STARTUP_PLAN=False
            ),
            patch.dict(
                os.environ, VLLM_ILU_DSV41_ONLINE_EPLB="off" if rank == 7 else "1"
            ),
            patch("vllm.distributed.get_dp_group", return_value=group),
            patch.object(torch.cuda, "current_device", return_value=0),
            patch.object(online_eplb, "_LAYERS", []),
            patch.object(online_eplb, "_DRAFT_LAYERS", []),
        ):
            state = online_eplb._CQWorkerState(cfg)
            state._reservation = Mock(return_value=(0, None, 16 << 20))
            assert state.reserve_memory(None, 16 << 30) == 0
            assert state._reservation.call_count == int(rank != 7)
            assert not state.active
            dist.barrier()
    finally:
        dist.destroy_process_group()


@pytest.mark.skipif(not torch.distributed.is_gloo_available(), reason="requires Gloo")
def test_single_rank_eplb_veto(tmp_path):
    # CPU-only group. No device or model initialization in the children.
    torch.multiprocessing.start_processes(
        _single_rank_veto,
        args=((tmp_path / "vote").as_uri(),),
        nprocs=8,
        start_method="forkserver",
    )


def test_eplb_reservation_reuses_ep16_ctx_thresholds(
    monkeypatch, stub_dsv41_kernels_ivcore30
):
    """[111880] EP16 EPLB _reservation must honor negotiated disp/owner caps."""
    from types import SimpleNamespace as NS

    from vllm_iluvatar.models.deepseek_v41.perf.ivcore30 import ep_p2p, online_eplb

    class _DummyWorker(online_eplb._CQWorkerState):
        def __init__(self, t_sizes, d_sizes):
            self.group = NS(world_size=16)
            self.swap = None
            self._profile_replay = (t_sizes, d_sizes)

        def _owns_eplb_state(self):
            return True

    def _run(disp, owner, t_sizes, d_sizes):
        t_ctx = NS(disp_max_tok=disp, owner_max_tok=owner, relay_profile="")
        d_ctx = NS(disp_max_tok=disp, owner_max_tok=owner, relay_profile="")
        monkeypatch.setattr(
            ep_p2p,
            "cached_context",
            lambda g, le, tk: t_ctx if tk == 6 else d_ctx,
        )
        monkeypatch.setattr(
            "vllm.distributed.get_ep_group",
            lambda: NS(device_communicator=NS(pynccl_comm=NS(disabled=False))),
        )
        monkeypatch.setattr(online_eplb, "_LAYERS", [object()])
        monkeypatch.setattr(online_eplb, "_DRAFT_LAYERS", [object()])
        from dsv41_kernels.ivcore30 import ep_comm

        monkeypatch.setattr(ep_comm, "prepare_moe_eplb", lambda *a: None, raising=False)
        w = _DummyWorker(t_sizes, d_sizes)
        # Small static_available_bytes makes it return plan info cleanly without GPU alloc
        res = w._reservation(NS(), static_available_bytes=64 << 30)
        return res

    # Default caps (16/48): Target 96 (>16) and Draft 96 (>48) are both reachable.
    res_def = _run(16, 48, [96], [96])
    assert res_def is not None and res_def[:2] == (16, 48)
    # Raised caps (192/192): Target 96 (<=192) and Draft 96 (<=192) stay on P2P.
    res_192 = _run(192, 192, [96], [96])
    assert res_192 is None


@pytest.mark.parametrize(
    "t_max,d_max,expected",
    [
        (256, 192, (None, 192)),
        (192, 256, None),
    ],
)
def test_ep8_reservation_uses_draft_relay_max_rows(
    monkeypatch, stub_dsv41_kernels_ivcore30, t_max, d_max, expected
):
    """[111907] EP8 Draft EPLB reservation must read relay_max_rows from d_ctx."""
    from types import SimpleNamespace as NS

    from dsv41_kernels.ivcore30 import ep_comm

    from vllm_iluvatar.models.deepseek_v41.perf.ivcore30 import ep_p2p, online_eplb

    class _DummyWorker(online_eplb._CQWorkerState):
        def __init__(self):
            self.group = NS(world_size=8)
            self.swap = None
            self._profile_replay = ([96], [240])

        def _owns_eplb_state(self):
            return True

    t_ctx = NS(relay_profile="vote6", relay_max_rows=t_max, direct=NS(relay_profile=""))
    d_ctx = NS(relay_profile="vote6", relay_max_rows=d_max, direct=NS(relay_profile=""))
    monkeypatch.setattr(
        ep_p2p, "cached_context", lambda g, le, tk: t_ctx if tk == 6 else d_ctx
    )
    monkeypatch.setattr(
        ep_p2p,
        "_relay_max_rows",
        lambda: (_ for _ in ()).throw(AssertionError("unexpected _relay_max_rows")),
    )
    monkeypatch.setattr(
        "vllm.distributed.get_ep_group",
        lambda: NS(device_communicator=NS(pynccl_comm=NS(disabled=False))),
    )
    monkeypatch.setattr(online_eplb, "_LAYERS", [object()])
    monkeypatch.setattr(online_eplb, "_DRAFT_LAYERS", [object()])
    monkeypatch.setattr(ep_comm, "prepare_moe_eplb", lambda *a: None, raising=False)

    res = _DummyWorker()._reservation(NS(), static_available_bytes=64 << 30)
    if expected is None:
        assert res is None
    else:
        assert res is not None and res[:2] == expected
