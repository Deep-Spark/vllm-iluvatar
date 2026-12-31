# SPDX-License-Identifier: Apache-2.0
"""M3.1 MoE DP/EP dispatch predicates and batched SwiGLU-OAI contracts."""

from __future__ import annotations

from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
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


def _build_minimax_dspark(monkeypatch):
    import vllm.model_executor.layers.vocab_parallel_embedding as vpe

    from vllm_iluvatar.models.minimax_m3 import dspark

    class _FakeDecoderLayer(torch.nn.Module):
        def __init__(self, *_args, **_kwargs):
            super().__init__()

    monkeypatch.setattr(vpe, "get_tensor_model_parallel_rank", lambda: 0)
    monkeypatch.setattr(vpe, "get_tensor_model_parallel_world_size", lambda: 1)
    monkeypatch.setattr(
        dspark.IluMiniMaxDSparkModel, "decoder_layer_cls", _FakeDecoderLayer
    )
    monkeypatch.setattr(
        dspark, "get_current_vllm_config", lambda: SimpleNamespace(cache_config=None)
    )
    monkeypatch.setattr(dspark, "get_draft_quant_config", lambda _: None)
    monkeypatch.setattr(
        dspark,
        "LogitsProcessor",
        lambda *a, **kw: SimpleNamespace(scale=1.0, soft_cap=None, head_dtype=None),
    )
    config = SimpleNamespace(
        vocab_size=128,
        hidden_size=32,
        num_hidden_layers=1,
        rms_norm_eps=1e-6,
        markov_rank=8,
        draft_vocab_size=128,
        use_aux_hidden_state=False,
        enable_confidence_head=False,
        has_own_lm_head=False,
        logit_scale=1.0,
    )
    vllm_config = SimpleNamespace(
        speculative_config=SimpleNamespace(
            draft_model_config=SimpleNamespace(hf_config=config)
        ),
        model_config=SimpleNamespace(
            dtype=torch.bfloat16,
            get_total_num_hidden_layers=lambda: 1,
            get_vocab_size=lambda: 128,
        ),
    )
    model = dspark.IluMiniMaxDSparkForCausalLM(vllm_config=vllm_config, prefix="draft")
    return model, dspark, vpe


def test_minimax_dspark_shared_vocab_layers_are_built_on_meta(monkeypatch):
    model, dspark, vpe = _build_minimax_dspark(monkeypatch)

    assert isinstance(model.model.embed_tokens, vpe.VocabParallelEmbedding)
    assert isinstance(model.lm_head, vpe.ParallelLMHead)
    assert model.model.embed_tokens.weight.device.type == "meta"
    assert model.lm_head.weight.device.type == "meta"

    assert dspark.qwen3_dflash.VocabParallelEmbedding is vpe.VocabParallelEmbedding
    assert dspark.qwen3_dflash.ParallelLMHead is vpe.ParallelLMHead

    assert model.model.markov_head.markov_w2.weight.device.type != "meta"
    with torch.device("cpu"):
        other_embed = dspark.qwen3_dflash.VocabParallelEmbedding(64, 32)
        other_head = dspark.qwen3_dflash.ParallelLMHead(64, 32)
    assert other_embed.weight.device.type != "meta"
    assert other_head.weight.device.type != "meta"


def test_minimax_dspark_meta_vocab_layers_alias_target_storage(monkeypatch):
    from vllm.v1.worker.gpu.spec_decode.eagle import utils as eagle_utils

    model, _dspark, vpe = _build_minimax_dspark(monkeypatch)
    target_embed = vpe.VocabParallelEmbedding(128, 32, prefix="target.embed_tokens")
    target_lm_head = vpe.ParallelLMHead(128, 32, prefix="target.lm_head")
    target_model = SimpleNamespace(
        model=SimpleNamespace(embed_tokens=target_embed),
        lm_head=target_lm_head,
    )
    monkeypatch.setattr(
        eagle_utils, "get_pp_group", lambda: SimpleNamespace(world_size=1)
    )

    eagle_utils.maybe_share_target_embed(model, model.model, target_model.model)
    target_head = eagle_utils.get_target_lm_head(target_model, target_model)
    assert eagle_utils._should_share(
        model, "has_own_lm_head", model.lm_head, target_head
    )
    del model.lm_head
    model.lm_head = target_head

    assert model.model.embed_tokens is target_embed
    assert (
        model.model.embed_tokens.weight.untyped_storage().data_ptr()
        == target_embed.weight.untyped_storage().data_ptr()
    )
    assert model.lm_head is target_lm_head
    assert (
        model.lm_head.weight.untyped_storage().data_ptr()
        == target_lm_head.weight.untyped_storage().data_ptr()
    )


def test_wrap_offloadable_module_honors_single_wrap_offloaders(monkeypatch):
    import vllm.model_executor.offloader as offloader_mod

    from vllm_iluvatar.models.minimax_m3 import model as m3_model

    calls = []

    class _SingleCallOffloader:
        supports_tower_offload = False

        def wrap_modules(self, modules_generator, prefix=""):
            assert not calls, "decoder-stack offloader must wrap only once"
            calls.append(prefix)
            return list(modules_generator)

    offloader = _SingleCallOffloader()
    monkeypatch.setattr(offloader_mod, "get_offloader", lambda: offloader)
    module = torch.nn.Identity()
    assert m3_model.wrap_offloadable_module(module, "model.embed_tokens") is module
    offloader.wrap_modules(iter([module]))
    assert m3_model.wrap_offloadable_module(module, "lm_head") is module
    assert len(calls) == 1


def test_wrap_offloadable_module_wraps_extra_modules_for_uva(monkeypatch):
    import vllm.model_executor.offloader as offloader_mod

    from vllm_iluvatar.models.minimax_m3 import model as m3_model

    calls = []

    class _TowerOffloader:
        supports_tower_offload = True

        def wrap_modules(self, modules_generator, prefix=""):
            calls.append(prefix)
            return list(modules_generator)

    monkeypatch.setattr(offloader_mod, "get_offloader", lambda: _TowerOffloader())
    module = torch.nn.Identity()
    assert m3_model.wrap_offloadable_module(module, "embed_tokens") is module
    assert m3_model.wrap_offloadable_module(module, "lm_head") is module
    assert calls == ["embed_tokens", "lm_head"]


def test_maybe_enable_ixmm_ll_decode_requires_dp_and_opt_in(monkeypatch):
    from vllm_iluvatar.model_executor.layers.fused_moe import (
        ilu_fused_moe_ep as ep,
    )
    from vllm_iluvatar.model_executor.layers.fused_moe import (
        ilu_ixmm_ll_decode as decode_mod,
    )
    from vllm_iluvatar.models.minimax_m3 import model as m3_model

    calls = []
    monkeypatch.setenv("VLLM_ILU_MINIMAX_M3_IXMM_LL_DECODE", "1")
    monkeypatch.setenv("VLLM_ILU_DISABLE_DEEPEP", "1")
    monkeypatch.setattr(ep, "_DECODE_EP_BACKEND", "deepep_low_latency")
    monkeypatch.setattr(ep, "decode_graph_token_capacities", lambda cfg, tp: (24,))
    monkeypatch.setattr(m3_model, "is_ivcore11", lambda: True)
    monkeypatch.setattr(decode_mod, "is_target_backbone_moe_layer", lambda p, c: True)
    monkeypatch.setattr(
        decode_mod,
        "enable_ixmm_ll_decode",
        lambda routed, capacities, **kw: calls.append(
            (routed, capacities, kw.get("switch_env"))
        ),
    )
    routed = object()
    moe = SimpleNamespace(
        tp_size=16,
        shared_experts=object(),
        experts=SimpleNamespace(
            routed_experts=routed,
            moe_config=SimpleNamespace(
                ep_size=16,
                pcp_size=1,
                in_dtype=torch.bfloat16,
                moe_parallel_config=SimpleNamespace(
                    all2all_backend="allgather_reducescatter"
                ),
            ),
        ),
    )
    moe._should_use_forward_dp_ep = lambda: True
    parallel = SimpleNamespace(
        data_parallel_size=1,
        enable_expert_parallel=True,
        expert_placement_strategy="linear",
        use_ubatching=False,
        enable_eplb=False,
    )
    vllm_config = SimpleNamespace(parallel_config=parallel)
    prefix = "model.layers.3.block_sparse_moe"
    m3_model.maybe_enable_ixmm_ll_decode(moe, vllm_config, prefix, object())
    assert calls == []

    parallel.data_parallel_size = 16
    m3_model.maybe_enable_ixmm_ll_decode(moe, vllm_config, prefix, object())
    assert calls == [
        (routed, (24,), decode_mod.MINIMAX_M3_IXMM_LL_DECODE_ENV)
    ]
    monkeypatch.setattr(m3_model, "is_ivcore11", lambda: False)
    m3_model.maybe_enable_ixmm_ll_decode(moe, vllm_config, prefix, object())
    assert calls == [
        (routed, (24,), decode_mod.MINIMAX_M3_IXMM_LL_DECODE_ENV)
    ]


def test_maybe_enable_ixmm_ll_decode_switch_off_does_not_opt_in(monkeypatch):
    from vllm_iluvatar.model_executor.layers.fused_moe import (
        ilu_fused_moe_ep as ep,
    )
    from vllm_iluvatar.model_executor.layers.fused_moe import (
        ilu_ixmm_ll_decode as decode_mod,
    )
    from vllm_iluvatar.models.minimax_m3 import model as m3_model

    calls = []
    monkeypatch.setenv("VLLM_ILU_MINIMAX_M3_IXMM_LL_DECODE", "0")
    monkeypatch.setenv("VLLM_ILU_DISABLE_DEEPEP", "1")
    monkeypatch.setattr(ep, "_DECODE_EP_BACKEND", "deepep_low_latency")
    monkeypatch.setattr(ep, "decode_graph_token_capacities", lambda cfg, tp: (24,))
    monkeypatch.setattr(m3_model, "is_ivcore11", lambda: True)
    monkeypatch.setattr(decode_mod, "is_target_backbone_moe_layer", lambda p, c: True)
    monkeypatch.setattr(
        decode_mod,
        "enable_ixmm_ll_decode",
        lambda routed, capacities, **kw: calls.append((routed, capacities)),
    )
    routed = object()
    moe = SimpleNamespace(
        tp_size=16,
        shared_experts=object(),
        experts=SimpleNamespace(
            routed_experts=routed,
            moe_config=SimpleNamespace(
                ep_size=16,
                pcp_size=1,
                in_dtype=torch.bfloat16,
                moe_parallel_config=SimpleNamespace(
                    all2all_backend="allgather_reducescatter"
                ),
            ),
        ),
    )
    moe._should_use_forward_dp_ep = lambda: True
    parallel = SimpleNamespace(
        data_parallel_size=16,
        enable_expert_parallel=True,
        expert_placement_strategy="linear",
        use_ubatching=False,
        enable_eplb=False,
    )
    vllm_config = SimpleNamespace(parallel_config=parallel)
    m3_model.maybe_enable_ixmm_ll_decode(
        moe, vllm_config, "model.layers.3.block_sparse_moe", object()
    )
    assert calls == []
    assert not hasattr(routed, decode_mod._CAPACITIES_ATTR)


def test_m31_moe_classes_mixin_ep_and_keep_ixinfer_w4a8():
    for cls in (MiniMaxM3MoE, IluMiniMaxM3MoE):
        mro_names = [base.__name__ for base in cls.__mro__]
        assert "IluFusedMoEEP" in mro_names
        source = cls.forward.__code__.co_names
        assert "_should_use_forward_dp_ep" in source
        assert "forward_dp_ep" in source
        init_names = cls.__init__.__code__.co_names
        assert "init_ep" in init_names
        assert "maybe_enable_ixmm_ll_decode" in init_names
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
    expert.gemm2_info = None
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

    swiglu_calls.clear()
    oai_calls.clear()
    result = expert.apply_group_gemv(
        output,
        x,
        w1,
        w2,
        torch.ones(1, 1),
        torch.zeros(1, 1, dtype=torch.int32),
        MoEActivation.SILU,
        2,
        None,
        torch.ones(4),
        None,
        None,
        None,
    )
    assert result.data_ptr() == output.data_ptr()
    assert oai_calls == []
    assert len(swiglu_calls) == 1
    assert swiglu_calls[0]["max_num_tokens_per_expert"] == 2
    assert swiglu_calls[0]["limit"] == 7.0


def test_compressed_tensors_batched_interleaved_oai_sets_uninterleave_false(
    monkeypatch,
):
    expert = batch.IluMoEBatchedExpertsW4A8.__new__(batch.IluMoEBatchedExpertsW4A8)
    expert.gemm2_info = None
    expert.swiglu_limit = 7.0
    captured = []

    def fake_grouped_oai(**kw):
        captured.append(kw)
        return torch.zeros(4, 32, dtype=torch.int8), torch.ones(4)

    monkeypatch.setattr(batch.ixff, "moe_group_gemv_swigluoai_quant", fake_grouped_oai)
    intermediate = torch.zeros(4, 64, dtype=torch.bfloat16)
    counts = torch.tensor([1, 2], dtype=torch.int32)
    expert._batched_oai_activation_quant(intermediate, "swigluoai", counts, 2)
    assert len(captured) == 1
    assert captured[0]["uninterleave"] is False
    assert captured[0]["max_num_tokens_per_expert"] == 2
    torch.testing.assert_close(captured[0]["expert_num_tokens"], counts)
    assert captured[0]["input"] is intermediate


def _make_group_gemm_expert(**overrides):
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
    expert.swiglu_alpha = None
    expert.swiglu_beta = None
    expert.w2_input_scale = None
    expert.gemm2_info = None
    expert.input_expert_token_offset_l1 = torch.zeros(1)
    expert.output_expert_token_offset_l1 = torch.zeros(1)
    expert.input_expert_token_offset_l2 = torch.zeros(1)
    expert.output_expert_token_offset_l2 = torch.zeros(1)
    for key, value in overrides.items():
        setattr(expert, key, value)
    return expert


def test_compressed_tensors_group_gemm_swigluoai_uses_grouped_format0_quant(
    monkeypatch,
):
    expert = _make_group_gemm_expert()
    x = torch.ones(4, 32, dtype=torch.int8)
    w1 = torch.zeros(2, 128, 32, dtype=torch.int8)
    w2 = torch.zeros(2, 32, 64, dtype=torch.int8)
    output = torch.full((4, 32), 7, dtype=torch.bfloat16)
    counts = torch.tensor([1, 2], dtype=torch.int32)
    meta = SimpleNamespace(expert_num_tokens=counts)
    gemm_calls = []
    grouped_oai_calls = []
    output_1 = torch.arange(4 * 128, dtype=torch.bfloat16).reshape(4, 128)

    def fake_group_gemm(**kw):
        gemm_calls.append(kw)
        if kw.get("output") is None:
            return output_1
        kw["output"].fill_(5)
        return kw["output"]

    def fake_grouped_oai(**kw):
        grouped_oai_calls.append(kw)
        return (
            torch.full((4, 64), 2, dtype=torch.int8),
            torch.full((4,), 0.5, dtype=torch.float32),
        )

    monkeypatch.setattr(batch.ixff, "moe_w4a8_group_gemm", fake_group_gemm)
    monkeypatch.setattr(
        batch.ixff, "moe_group_gemv_swigluoai_quant", fake_grouped_oai
    )

    expert.apply_group_gemm(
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
        meta,
    )

    assert torch.all(output == 5)
    assert len(gemm_calls) == 2
    assert len(grouped_oai_calls) == 1
    oai = grouped_oai_calls[0]
    assert oai["input"] is output_1
    assert oai["output_format"] == 0
    assert oai["uninterleave"] is True
    assert oai["alpha"] == 1.702
    assert oai["beta"] == 1.0
    assert oai["limit"] == 7.0
    assert oai["max_num_tokens_per_expert"] == 2
    torch.testing.assert_close(oai["expert_num_tokens"], counts)

    w2_input = gemm_calls[1]["input"]
    assert w2_input.dtype == torch.int8
    assert tuple(w2_input.shape) == (4, 64)
    assert torch.all(w2_input == 2)
    w2_scales = gemm_calls[1]["i_scales"]
    assert w2_scales.dtype == torch.float32
    assert tuple(w2_scales.shape) == (4,)
    torch.testing.assert_close(w2_scales, torch.full((4,), 0.5))
    assert [kw["dst_to_src"] for kw in gemm_calls] == [None, None]


def test_compressed_tensors_swigluoai_rejects_static_w2_input_scale():
    expert = _make_group_gemm_expert(w2_input_scale=torch.ones(2, 64))
    intermediate = torch.zeros(4, 128, dtype=torch.bfloat16)
    counts = torch.tensor([1, 2], dtype=torch.int32)
    for fn in (
        expert._batched_oai_activation_quant,
        expert._batched_oai_activation_quant_gemm,
    ):
        with pytest.raises(NotImplementedError):
            fn(intermediate, "swigluoai_uninterleave", counts, 2)


def test_compressed_tensors_gemm_swigluoai_rejects_nonzero_padding():
    expert = _make_group_gemm_expert(
        gemm2_info=SimpleNamespace(get_pad_k=lambda: 40)
    )
    intermediate = torch.zeros(4, 64, dtype=torch.bfloat16)
    counts = torch.tensor([1, 2], dtype=torch.int32)
    with pytest.raises(NotImplementedError):
        expert._batched_oai_activation_quant_gemm(
            intermediate, "swigluoai_uninterleave", counts, 2
        )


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
