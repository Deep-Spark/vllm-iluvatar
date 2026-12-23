# SPDX-License-Identifier: Apache-2.0
"""M3.1 MoE DP/EP dispatch predicates and batched SwiGLU-OAI contracts."""

from __future__ import annotations

from types import SimpleNamespace
from unittest.mock import MagicMock

import torch
from vllm.model_executor.layers.fused_moe import MoEActivation

from vllm_iluvatar.model_executor.layers.fused_moe.experts.ilu_ixinfer_w4a8 import (
    IxInferW4A8Backend,
)
from vllm_iluvatar.model_executor.layers.fused_moe import ilu_fused_moe_ep as ep
from vllm_iluvatar.model_executor.layers.fused_moe.ilu_fused_moe_ep import (
    IluFusedMoEEP,
)
from vllm_iluvatar.model_executor.layers.quantization.compressed_tensors.compressed_tensors_moe import (
    ilu_moe_batch_experts_w4a8 as batch,
)
from vllm_iluvatar.models.minimax_m3.mxfp8.model import (
    MiniMaxM3MoE,
    MiniMaxM3SparseForCausalLM,
)
from vllm_iluvatar.models.minimax_m3.w4a8.model import (
    IluMiniMaxM3MoE,
    IluMiniMaxM3SparseForCausalLM,
)


def _stub_moe(cls):
    moe = cls.__new__(cls)
    torch.nn.Module.__init__(moe)
    object.__setattr__(moe, "experts", MagicMock())
    object.__setattr__(moe, "gate", MagicMock())
    return moe


def test_m31_moe_classes_mixin_ep_and_keep_ixinfer_w4a8():
    for cls in (MiniMaxM3MoE, IluMiniMaxM3MoE):
        mro_names = [base.__name__ for base in cls.__mro__]
        assert "IluFusedMoEEP" in mro_names
        source = cls.forward.__code__.co_names
        assert "_should_use_forward_dp_ep" in source
        assert "forward_dp_ep" in source
        init_names = cls.__init__.__code__.co_names
        assert "init_ep" in init_names
        assert "enable_ixmm_ll_decode" not in init_names
        assert "enable_ixmm_ll_decode" not in source

    for cls in (MiniMaxM3SparseForCausalLM, IluMiniMaxM3SparseForCausalLM):
        assert "set_max_num_seqs_from_config" in cls.__init__.__code__.co_names


def test_m31_moe_forward_uses_dp_ep_only_when_gate_says_so():
    for cls in (MiniMaxM3MoE, IluMiniMaxM3MoE):
        moe = _stub_moe(cls)
        hidden_states = torch.zeros((2, 4))
        moe._should_use_forward_dp_ep = MagicMock(return_value=True)
        moe.forward_dp_ep = MagicMock(return_value=hidden_states + 1)

        output = moe.forward(hidden_states)

        moe.forward_dp_ep.assert_called_once()
        torch.testing.assert_close(moe.forward_dp_ep.call_args.args[0], hidden_states)
        moe.gate.assert_not_called()
        moe.experts.assert_not_called()
        torch.testing.assert_close(output, hidden_states + 1)


def test_m31_moe_forward_keeps_standard_experts_without_dp_ep():
    for cls in (MiniMaxM3MoE, IluMiniMaxM3MoE):
        moe = _stub_moe(cls)
        hidden_states = torch.zeros((2, 4))
        router_logits = torch.ones((2, 3), dtype=torch.float32)
        moe._should_use_forward_dp_ep = MagicMock(return_value=False)
        moe.gate.return_value = (router_logits, None)
        moe.experts.return_value = hidden_states + 2

        output = moe.forward(hidden_states)

        moe.gate.assert_called_once()
        torch.testing.assert_close(moe.gate.call_args.args[0], hidden_states)
        moe.experts.assert_called_once()
        torch.testing.assert_close(
            moe.experts.call_args.kwargs["hidden_states"], hidden_states
        )
        assert moe.experts.call_args.kwargs["router_logits"] is router_logits
        torch.testing.assert_close(output, hidden_states + 2)


def test_decode_override_requires_all_ranks_decode_only(monkeypatch):
    moe = IluFusedMoEEP()
    monkeypatch.setattr(
        "vllm_iluvatar.model_executor.layers.fused_moe.ilu_fused_moe_ep._DECODE_EP_BACKEND",
        "deepep_low_latency",
    )
    monkeypatch.setattr(moe, "_is_all_ranks_decode_only", lambda: False)
    assert moe._use_decode_ep_override() is False
    monkeypatch.setattr(moe, "_is_all_ranks_decode_only", lambda: True)
    assert moe._use_decode_ep_override() is True


def test_ixinfer_batched_swigluoai_is_accepted():
    assert "swigluoai" in IxInferW4A8Backend.supported_batched_activations
    assert "swigluoai_uninterleave" in IxInferW4A8Backend.supported_batched_activations
    source = IxInferW4A8Backend.run_batched.__code__.co_names
    assert "moe_group_gemv_swigluoai_quant" in source
    import inspect

    run_src = inspect.getsource(IxInferW4A8Backend.run_batched)
    assert "uninterleave=" in run_src
    w2_call = run_src.split('"w2"', 1)[1]
    assert "order=" not in w2_call


def test_compressed_tensors_batched_oai_skips_swiglu_quant(monkeypatch):
    expert = batch.IluMoEBatchedExpertsW4A8.__new__(batch.IluMoEBatchedExpertsW4A8)
    expert.quant_mode = "w4a8"
    expert.version, expert.group_size, expert.format, expert.out_dtype = (
        2,
        -1,
        "NN",
        torch.bfloat16,
    )
    expert.quant_config = SimpleNamespace(
        w1_scale=torch.ones(2, 128),
        w2_scale=torch.ones(2, 64),
        g1_alphas=None,
        g2_alphas=None,
        w1_zp=None,
        w2_zp=None,
        w1_bias=None,
        w2_bias=None,
    )
    expert.swiglu_limit = 7.0
    expert.w2_input_scale = None
    expert._interleave_buf = None
    expert.gemm2_info = None
    monkeypatch.setattr(batch, "_native_grouped_swigluoai_quant_ready", lambda: True)
    x = torch.ones(4, 64, dtype=torch.int8)
    w1 = torch.zeros(2, 64, 64, dtype=torch.int8)
    w2 = torch.zeros(2, 64, 32, dtype=torch.int8)
    output = torch.full((4, 64), 7, dtype=torch.bfloat16)
    dense = torch.zeros(5, dtype=torch.uint32)
    swiglu_calls = []
    oai_calls = []
    dense_oai_calls = []
    gemv_calls = []

    monkeypatch.setattr(
        batch.ixff,
        "moe_group_gemv_reformat_input_fused_dense",
        lambda **kw: (kw["input"], kw["input_scales"], dense),
    )
    monkeypatch.setattr(
        batch.ixff,
        "moe_group_gemv_swiglu_quant",
        lambda **kw: swiglu_calls.append(kw) or (
            torch.zeros(4, 32, dtype=torch.int8),
            torch.ones(4),
        ),
    )

    def fake_grouped_oai(**kw):
        oai_calls.append(kw)
        return torch.zeros(4, 32, dtype=torch.int8), torch.ones(4)

    monkeypatch.setattr(
        batch.ixff, "moe_group_gemv_swigluoai_quant", fake_grouped_oai
    )
    monkeypatch.setattr(
        batch.ixff,
        "activation_swigluoai_dynamic_scaled_int8",
        lambda **kw: dense_oai_calls.append(kw) or (
            torch.zeros(4, 32, dtype=torch.int8),
            torch.ones(4),
        ),
    )

    def fake_gemv(**kw):
        gemv_calls.append(kw)
        out = kw.get("output")
        if out is None:
            return torch.zeros(4, 64, dtype=torch.bfloat16)
        out.fill_(3)
        return out

    monkeypatch.setattr(batch, "w4a8_group_gemv", fake_gemv)
    result = expert.apply_group_gemv(
        output,
        x,
        w1,
        w2,
        torch.ones(1, 1),
        torch.zeros(1, 1, dtype=torch.int32),
        MoEActivation.SWIGLUOAI_UNINTERLEAVE,
        2,
        None,
        torch.ones(4),
        None,
        None,
        None,
    )
    assert result.data_ptr() == output.data_ptr()
    assert swiglu_calls == []
    assert dense_oai_calls == []
    assert len(oai_calls) == 1
    assert oai_calls[0]["uninterleave"] is True
    assert oai_calls[0]["max_num_tokens_per_expert"] == 2
    torch.testing.assert_close(
        oai_calls[0]["expert_num_tokens"],
        torch.full([2], 2, dtype=torch.int32),
    )
    assert [kw["dst_to_src"] for kw in gemv_calls] == [None, None]


def test_compressed_tensors_batched_interleaved_oai_sets_uninterleave_false(
    monkeypatch,
):
    expert = batch.IluMoEBatchedExpertsW4A8.__new__(batch.IluMoEBatchedExpertsW4A8)
    expert.gemm2_info = None
    expert._interleave_buf = None
    expert.swiglu_limit = 7.0
    captured = []
    monkeypatch.setattr(batch, "_native_grouped_swigluoai_quant_ready", lambda: True)

    def fake_grouped_oai(**kw):
        captured.append(kw)
        return torch.zeros(4, 32, dtype=torch.int8), torch.ones(4)

    monkeypatch.setattr(batch.ixff, "moe_group_gemv_swigluoai_quant", fake_grouped_oai)
    intermediate = torch.zeros(4, 64, dtype=torch.bfloat16)
    counts = torch.tensor([1, 2], dtype=torch.int32)
    expert._batched_activation_quant(
        intermediate, MoEActivation.SWIGLUOAI, counts, 2
    )
    assert len(captured) == 1
    assert captured[0]["uninterleave"] is False
    assert captured[0]["max_num_tokens_per_expert"] == 2
    torch.testing.assert_close(captured[0]["expert_num_tokens"], counts)
    assert captured[0]["input"] is intermediate


def test_ixinfer_standard_swigluoai_keeps_dense_quant():
    import inspect

    source = IxInferW4A8Backend._activation_quant.__code__.co_names
    assert "activation_swigluoai_dynamic_scaled_int8" in source
    assert "moe_group_gemv_swigluoai_quant" not in source
    run_src = inspect.getsource(IxInferW4A8Backend._activation_quant)
    assert "uninterleave=" in run_src
    assert "copy_" not in run_src
    assert "gemm1_interleaved" not in inspect.getsource(IxInferW4A8Backend)


def test_m31_dspark_ll_token_budget_covers_tp4_decode(monkeypatch):
    config = SimpleNamespace(
        scheduler_config=SimpleNamespace(max_num_seqs=32),
        speculative_config=SimpleNamespace(num_speculative_tokens=5),
    )
    monkeypatch.setattr(ep, "_MAX_NUM_SEQS", None)
    monkeypatch.setattr(ep, "get_current_vllm_config_or_none", lambda: None)
    monkeypatch.setattr(ep, "VLLM_ILU_LL_FUSED_AG_AR", True)
    monkeypatch.setattr(ep, "VLLM_ILU_DEEPEP_USE_SCATTER", True)
    monkeypatch.setattr(ep, "get_tensor_model_parallel_world_size", lambda: 4)

    ep.set_max_num_seqs_from_config(config)

    assert ep._get_max_num_seqs() == 192
    assert ep._decode_ll_max_tokens_per_rank() == 48


def test_init_ep_refreshes_unscaled_max_num_seqs(monkeypatch):
    monkeypatch.setattr(ep, "_DECODE_EP_BACKEND", "deepep_low_latency")
    monkeypatch.setattr(ep, "_MAX_NUM_SEQS", 32)
    monkeypatch.setattr(ep.IluFusedMoEEP, "_dp_ep_ll_preinit_done", False)
    monkeypatch.setattr(ep.IluFusedMoEEP, "_dp_ep_ll_preinit_shapes", set())
    config = SimpleNamespace(
        scheduler_config=SimpleNamespace(max_num_seqs=32),
        speculative_config=SimpleNamespace(num_speculative_tokens=5),
    )
    monkeypatch.setattr(ep, "get_current_vllm_config_or_none", lambda: config)

    ffn = IluFusedMoEEP()
    ffn.experts = SimpleNamespace(
        routed_experts=SimpleNamespace(_ensure_moe_quant_config_init=lambda: None),
        moe_config=SimpleNamespace(
            num_experts=128,
            experts_per_token=4,
            moe_parallel_config=SimpleNamespace(
                dp_size=4, use_ep=True, all2all_backend="allgather_reducescatter"
            ),
        ),
        _quant_method=SimpleNamespace(supports_internal_mk=True, is_monolithic=False),
    )
    ffn._get_forward_dp_ep_ll_all2all = lambda: None
    ffn.init_ep()
    assert ep._MAX_NUM_SEQS == 192
