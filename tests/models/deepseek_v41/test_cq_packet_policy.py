"""DP-wide CQ packet decisions, including empty and uneven contributions."""

from contextlib import nullcontext
from types import SimpleNamespace
from unittest.mock import Mock, patch

import pytest
import torch

from tests.conftest import COREX30_AVAILABLE

if not COREX30_AVAILABLE:
    pytest.skip("requires a CoreX30 device", allow_module_level=True)
pytest.importorskip("dsv41_kernels.ivcore30")
from vllm_iluvatar.models.deepseek_v41.perf.ivcore30 import ep_p2p, moe


@pytest.mark.parametrize("top_k", [3, 6])
@pytest.mark.parametrize("with_shared", [False, True])
def test_p2p_returns_rank_local_output(monkeypatch, top_k, with_shared):
    rows = 120 if top_k == 3 else 12
    sizes = [rows] * 8
    meta = SimpleNamespace(
        all_ranks_decode_only=True,
        num_tokens_across_dp_cpu=torch.tensor(sizes),
        get_chunk_sizes_across_dp_rank=lambda: sizes,
    )
    ctx = SimpleNamespace(dp_metadata=meta, is_padding=None)
    monkeypatch.setattr(moe, "get_forward_context", lambda: ctx)
    group = Mock(world_size=len(sizes), rank_in_group=0)
    monkeypatch.setattr(moe, "get_dp_group", lambda: group)

    runner = Mock()
    runner.router.top_k = top_k
    runner._compact_gate_supported.return_value = True
    runner._sequence_parallel_context.side_effect = nullcontext
    runner._joint_gate_shared.return_value = None
    x = torch.empty(rows, 5120, dtype=torch.bfloat16)
    runner._prepare_routed_input.return_value = (
        x.to(torch.int8),
        torch.ones(rows),
        x.dtype,
    )
    local_output = (torch.empty_like(x), x) if with_shared else x
    monkeypatch.setattr(ep_p2p, "try_run_ep_p2p_moe", Mock(return_value=local_output))

    result = moe.CQMoERunner._forward_impl(runner, x, None, None)

    assert result is local_output
    runner._maybe_combine.assert_not_called()
    group.all_gatherv.assert_not_called()


@pytest.mark.parametrize(
    "top_k,sizes,compact",
    [
        (3, [96] * 8, True),
        (3, [97] * 8, True),
        (3, [50] * 16, True),
        (3, [256] * 8, True),
        (3, [0, 8, 2, 96, 7, 1, 17, 4], True),
        (3, [96, 96, 96, 96, 96, 96, 96, 257], False),
        (6, [120] * 8, True),
        (6, [512] * 8, True),
        (6, [1, 2, 3, 4, 5, 6, 7, 513], False),
    ],
)
def test_forward_packet_policy(top_k, sizes, compact):
    meta = SimpleNamespace(
        all_ranks_decode_only=True,
        num_tokens_across_dp_cpu=torch.tensor(sizes),
        get_chunk_sizes_across_dp_rank=lambda: sizes,
    )
    ctx = SimpleNamespace(dp_metadata=meta, is_padding=None)
    runner = moe.CQMoERunner.__new__(moe.CQMoERunner)
    torch.nn.Module.__init__(runner)
    runner.routed_input_transform = None
    runner.router = SimpleNamespace(top_k=top_k)
    runner._compact_gate_supported = lambda: True
    runner._sequence_parallel_context = nullcontext
    runner._shared_experts = Mock()
    runner.routed_experts = Mock()
    runner._ag_shared_overlap_enabled = False
    runner._maybe_combine = Mock()
    runner._local_packet = lambda x, *args: torch.empty(len(x), 5184, dtype=torch.int8)
    group = Mock(world_size=len(sizes))
    gathered = group.all_gatherv.return_value = torch.empty(
        sum(sizes), 5184, dtype=torch.int8
    )
    routes = (
        torch.randn(sum(sizes), 6),
        torch.randint(0, 64, (sum(sizes), 6), dtype=torch.int32),
    )
    with (
        patch.object(moe, "get_forward_context", return_value=ctx),
        patch.object(moe, "get_dp_group", return_value=group),
        patch.object(moe.router, "unpack_moe_packet", return_value=routes),
        patch.object(moe.IluMoERunner, "_forward_impl") as generic,
    ):
        for rank, rows in enumerate(sizes):
            group.rank_in_group = rank
            x = torch.empty(rows, 5120, dtype=torch.bfloat16)
            q = torch.empty_like(x, dtype=torch.int8)
            runner._forward_impl(x, None, (q, torch.ones(rows, 1), x.dtype))
            if compact:
                generic.assert_not_called()
                (local,), keys = group.all_gatherv.call_args
                assert local.shape == (rows, 5184) and keys == dict(dim=0, sizes=sizes)
                kwargs = runner.routed_experts.forward_modular.call_args.kwargs
                assert kwargs["x"][0] is gathered and kwargs["x"][1:] == (5120, x.dtype)
                torch.testing.assert_close(kwargs["topk_weights"], routes[0][:, :top_k])
                torch.testing.assert_close(kwargs["topk_ids"], routes[1][:, :top_k])
                runner._maybe_combine.assert_called_once()
            else:
                generic.assert_called_once()
                group.all_gatherv.assert_not_called()
            runner._maybe_combine.reset_mock()
            generic.reset_mock()
            group.all_gatherv.reset_mock()
        meta.all_ranks_decode_only = False
        assert not moe._use_compact_packet(top_k, meta)


@pytest.mark.parametrize(
    "rows,overlap,use_joint",
    [
        (0, False, False),
        (6, False, True),
        (32, False, True),
        (33, False, True),
        (80, False, True),
        (96, False, True),
        (97, False, True),
        (100, False, True),
        (257, False, False),
        (6, True, False),
    ],
)
def test_joint_draft_gate_shared(monkeypatch, rows, overlap, use_joint):
    runner = moe.CQMoERunner.__new__(moe.CQMoERunner)
    torch.nn.Module.__init__(runner)
    layer = moe.CQSharedMLP.__new__(moe.CQSharedMLP)
    torch.nn.Module.__init__(layer)
    q = torch.empty(rows, 5120, dtype=torch.int8)
    s = torch.ones(rows, 1)
    gate = torch.empty(128, 5120, dtype=torch.bfloat16)
    bias = torch.ones(128)
    w13, c13 = object(), torch.ones(4608)
    x = torch.empty(rows, 5120, dtype=torch.bfloat16)
    padding = torch.zeros(rows, dtype=torch.bool)
    ids = torch.arange(rows)
    shared_input = (q, s, x.dtype)
    layer._shared_w13_inputs = Mock(return_value=(q, s, w13, c13))
    runner._shared_experts = SimpleNamespace(_layer=layer)
    runner.router = SimpleNamespace(
        top_k=3, e_score_correction_bias=bias, routed_scaling_factor=1.5
    )
    runner.gate = SimpleNamespace(weight=gate)
    runner._ag_shared_overlap_enabled = overlap
    native = Mock()
    monkeypatch.setattr(moe.router, "draft_gate_shared_packet_128", native)
    monkeypatch.setattr(
        moe.torch.cuda, "current_stream", lambda device: SimpleNamespace(cuda_stream=42)
    )
    monkeypatch.setattr(moe, "_gate_workspace", lambda *args: (object(), object()))
    monkeypatch.setattr(
        moe, "_shared_activation_scratch", lambda *args: torch.empty(128, 2304)
    )
    result = runner._joint_gate_shared(x, shared_input, padding, ids)
    if not use_joint:
        assert result is None
        native.assert_not_called()
        return
    layer._shared_w13_inputs.assert_called_once_with(shared_input, max_rows=rows)
    packet, act = result
    assert packet.shape == (rows, 5184) and packet.dtype == torch.int8
    assert isinstance(act, moe.SharedW2Input)
    assert act.values.shape == (rows, 2304) and act.scales.shape == (rows,)
    args = native.call_args.args
    assert args[0] is x and args[3] is q and args[4].data_ptr() == s.data_ptr()
    assert args[5] is gate and args[6] is w13 and args[7].data_ptr() == c13.data_ptr()
    assert args[8] is bias and args[9] is padding and args[10] is ids
    assert args[12].shape == (rows, 2304)
    assert args[14] is packet and args[15] is act.values and args[16] is act.scales
    assert args[17:] == (1e-20, 1.5, -1)
    layer._shared_w2 = Mock()
    assert layer(act) is layer._shared_w2.return_value
    layer._shared_w2.assert_called_once_with(act.values, act.scales)
    assert layer._shared_w13_inputs.call_count == 1


@pytest.mark.skipif(torch.cuda.device_count() == 0, reason="requires a visible CQ GPU")
def test_n32_swizzled_routed_panels_and_unswizzle_on_gpu():
    from dsv41_kernels.ivcore30 import routed_expert

    from vllm_iluvatar.models.deepseek_v41.perf.ivcore30.routed_experts import (
        _nn_weight,
    )

    rng = torch.Generator().manual_seed(9100)
    experts = 8
    w13_raw = torch.randint(
        -128, 128, (experts, 5120, 2304), generator=rng, dtype=torch.int8
    ).cuda()
    s13_raw = torch.rand((experts, 4608), generator=rng, dtype=torch.float32).cuda()
    w2_raw = torch.randint(
        -128, 128, (experts, 2304, 2560), generator=rng, dtype=torch.int8
    ).cuda()
    s2_raw = torch.rand((experts, 5120), generator=rng, dtype=torch.float32).cuda()

    panels13 = routed_expert.pack_moe_w13_panels(w13_raw, allow_any_experts=True)
    panels2 = routed_expert.pack_moe_w2(w2_raw, allow_any_experts=True)
    s13_swz = routed_expert.swizzle_n32(s13_raw)
    s2_swz = routed_expert.swizzle_n32(s2_raw)

    assert torch.equal(_nn_weight(panels13), w13_raw)
    assert torch.equal(_nn_weight(panels2), w2_raw)
    assert torch.equal(routed_expert.unswizzle_n32(s13_swz), s13_raw)
    assert torch.equal(routed_expert.unswizzle_n32(s2_swz), s2_raw)

    rows = 24
    act13 = torch.randint(-8, 8, (rows, 5120), generator=rng, dtype=torch.int8).cuda()
    sa13 = torch.full((rows,), 0.125, device="cuda", dtype=torch.float32)
    layout = torch.zeros((experts, 2), device="cuda", dtype=torch.int32)
    layout[0, 0], layout[0, 1] = 0, rows
    out_panel = routed_expert.moe_grouped_w13(act13, sa13, layout, panels13, s13_swz)
    out_raw = routed_expert.moe_grouped_w13(act13, sa13, layout, w13_raw, s13_raw)
    assert torch.equal(out_panel, out_raw)


@pytest.mark.skipif(torch.cuda.device_count() == 0, reason="requires a visible CQ GPU")
def test_draft_packet_reenables_smex_fastpath_and_falls_back_on_16b_packet(monkeypatch):
    """Verify C1: _draft_packet passes row_routes=None on 64B packet and header=False on 16B packet."""
    from dsv41_kernels.ivcore30 import routed_expert

    from vllm_iluvatar.models.deepseek_v41.perf.ivcore30 import routed_experts as re_mod

    method = re_mod.CQOnlineW4A8.__new__(re_mod.CQOnlineW4A8)
    tokens, local_experts = 160, 8
    w13 = routed_expert.pack_moe_w13_panels(
        torch.zeros((local_experts, 5120, 2304), dtype=torch.int8, device="cuda"),
        allow_any_experts=True,
    )
    w2 = routed_expert.pack_moe_w2(
        torch.zeros((local_experts, 2304, 2560), dtype=torch.int8, device="cuda"),
        allow_any_experts=True,
    )
    layer = SimpleNamespace(
        local_num_experts=local_experts,
        global_num_experts=128,
        _eplb_meta=None,
        w13_weight=w13,
        w13_weight_scale=torch.ones((local_experts, 4608), device="cuda"),
        w2_weight=w2,
        w2_weight_scale=torch.ones((local_experts, 5120), device="cuda"),
    )
    real_prep = routed_expert.draft_moe_prepare_16_top3
    recorded = []

    def spy_prep(*args):
        # args[10] is row_routes_ws, args[15] is use_packet_header
        recorded.append((args[10], args[15]))
        return real_prep(*args)

    monkeypatch.setattr(routed_expert, "draft_moe_prepare_16_top3", spy_prep)

    # 1) 64B-aligned standard packet -> header=True and row_routes_ws is None (unlocks SMEX fastpath!)
    pkt_64 = torch.zeros((tokens, 5184), dtype=torch.int8, device="cuda")
    pkt_64[:, 5120:5124].view(torch.float32).fill_(0.25)
    footer_64 = pkt_64[:, 5124:5172].view(torch.float32)
    out_64 = method._draft_packet(
        layer, pkt_64, footer_64[:, :3], footer_64[:, 6:9].view(torch.int32), 0
    )
    assert out_64.shape == (tokens, 5120)
    assert recorded[-1] == (None, True)

    # 2) 16B-aligned-but-not-64B-aligned packet -> header=False fallback (no exception!)
    slab = torch.zeros((tokens * 5184 + 16,), dtype=torch.int8, device="cuda")
    pkt_16 = slab[16:].view(tokens, 5184)
    assert pkt_16.data_ptr() % 16 == 0 and pkt_16.data_ptr() % 64 != 0
    pkt_16[:, 5120:5124].view(torch.float32).fill_(0.25)
    footer_16 = pkt_16[:, 5124:5172].view(torch.float32)
    out_16 = method._draft_packet(
        layer, pkt_16, footer_16[:, :3], footer_16[:, 6:9].view(torch.int32), 0
    )
    assert out_16.shape == (tokens, 5120)
    assert recorded[-1] == (None, False)


def test_joint_target_gate_shared_requires_64b_alignment_on_33_to_256(monkeypatch):
    """Verify A2: _joint_gate_shared returns None instead of throwing when top_k=6, rows=64 and x is only 16B aligned."""
    rows = 64
    runner = moe.CQMoERunner.__new__(moe.CQMoERunner)
    torch.nn.Module.__init__(runner)
    layer = moe.CQSharedMLP.__new__(moe.CQSharedMLP)
    torch.nn.Module.__init__(layer)
    q = torch.empty(rows, 5120, dtype=torch.int8)
    s = torch.ones(rows, 1)
    gate = torch.empty(384, 5120, dtype=torch.bfloat16)
    bias = torch.ones(384)
    w13, c13 = object(), torch.ones(4608)
    x_slab = torch.empty(rows * 5120 + 8, dtype=torch.bfloat16)
    offset = 8 if (x_slab.data_ptr() + 16) % 64 != 0 else 16
    x_16b = x_slab[offset : offset + rows * 5120].view(rows, 5120)
    assert x_16b.data_ptr() % 16 == 0 and x_16b.data_ptr() % 64 != 0
    layer._shared_w13_inputs = Mock(return_value=(q, s, w13, c13))
    runner._shared_experts = SimpleNamespace(_layer=layer)
    runner.router = SimpleNamespace(
        top_k=6, e_score_correction_bias=bias, routed_scaling_factor=1.5
    )
    runner.gate = SimpleNamespace(weight=gate)
    runner._ag_shared_overlap_enabled = False
    monkeypatch.setattr(
        moe.router, "FULL_TARGET_GATE_SHARED_ROWS", (64,), raising=False
    )
    assert runner._joint_gate_shared(x_16b, (q, s, x_16b.dtype), None, None) is None
