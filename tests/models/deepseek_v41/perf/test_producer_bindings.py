# SPDX-License-Identifier: Apache-2.0
"""Exercise producer instance wiring without allocating device weights."""

from types import SimpleNamespace as NS
from unittest.mock import Mock, patch

import pytest
import torch

from vllm_iluvatar.models.deepseek_v41.perf.ivcore30 import prefill, settings
from vllm_iluvatar.models.deepseek_v41.perf.ivcore30.producer import (
    attention,
    decoder,
    engram,
    indexer,
    moe,
    quantization,
)


def test_no_features_does_not_import_kernels(monkeypatch):
    for flag in ("OPS_300", "MHC_FUSE_300", "ENGRAM_OPT_300"):
        monkeypatch.setitem(vars(settings), "VLLM_ILU_PREFILL_" + flag, False)
    with patch.dict("sys.modules", {"dsv41_kernels.prefill_300": None}):
        monkeypatch.setitem(vars(settings), "VLLM_ILU_PREFILL_OPS_300_STRICT", True)
        assert prefill.load_kernels(None) is None


def test_lookup_owned_by_embedding():
    first, other = [
        NS(
            _lookup=Mock(),
            _dev_weight=None,
            _dev_scale=None,
            start_idx=1,
            end_idx=2,
            head_start=0,
            local_cols=1,
        )
        for _ in range(2)
    ]
    original = first._lookup
    ops = NS(maybe_prefill_engram_lookup=Mock(side_effect=[True, False]))
    engram.bind_lookup(first, ops)
    first._lookup(1, 2)
    original.assert_not_called()
    first._lookup(3, 4)
    original.assert_called_once_with(3, 4)
    other._lookup(5, 6)
    other._lookup.assert_called_once_with(5, 6)
    assert ops.maybe_prefill_engram_lookup.call_count == 2


def test_qwrite_publishes_only_on_success(monkeypatch):
    monkeypatch.setitem(vars(attention.envs), "VLLM_ILU_V41_FUSED_Q_QUANT", True)
    q = torch.empty(512, 2)
    attn = NS(
        swa_cache_layer=NS(prefix="s", kv_cache=None),
        kv_cache_dtype="fp8_e4m3",
        _q_fp8_pt=q,
        _q_scale_pt=q,
        kv_scale=1.0,
        cos_sin=None,
        _padded_insert_slots=lambda s, n: s,
    )
    swa = NS(slot_mapping=None, num_decode_tokens=0, num_prefills=1)
    ops = NS(
        maybe_prefill_qwrite=Mock(side_effect=[True, False, RuntimeError("native")])
    )
    original = Mock(return_value=q)
    args = (attn, ops, original, q, None, None, {"s": swa})
    assert attention._insert(*args) is q
    assert attn._prefill_q_source == (q.data_ptr(), 512, 8)
    original.assert_not_called()
    attention._insert(*args)
    assert attn._prefill_q_source is None
    with pytest.raises(RuntimeError, match="native"):
        attention._insert(*args)
    assert original.call_count == 1
    swa.num_decode_tokens = 1
    attention._insert(*args)
    assert original.call_count == 2 and ops.maybe_prefill_qwrite.call_count == 3


def test_fmha_decline_and_inverse_rope(monkeypatch):
    native = Mock()
    monkeypatch.setattr(attention.ixfops, "fmhadsa", native, raising=False)
    q = torch.empty(512, 64, 1)
    attn = NS(
        _fp8_query=Mock(return_value=(q, None)),
        swa_cache_layer=NS(kv_cache=None),
        _tile_window=lambda x: x,
        scale=1.0,
        kv_scale=1.0,
        attn_sink=None,
    )
    ops = NS(maybe_prefill_fmha=Mock(side_effect=[True, False]))
    original = Mock(return_value=True)
    args = (attn, ops, original, q, None, None, None, None, None, None)
    assert attention._fmha(*args, True) is False
    native.assert_not_called()
    assert attention._fmha(*args, True) is False
    native.assert_called_once()
    assert attn._fp8_query.call_count == 2
    assert attention._fmha(*args, False) is True
    original.assert_called_once()


def test_mhc_post_pre_decline_keeps_delayed_post(monkeypatch):
    x = torch.empty(256, 1)
    fused = (x, 1, 2, x, 3, None, None)
    layer = NS(
        hc_ffn_fn=x,
        hc_ffn_scale=x,
        hc_ffn_base=x,
        ffn_norm=NS(weight=x),
        rms_norm_eps=1e-6,
        hc_eps=1e-6,
        hc_post_alpha=2.0,
        hc_sinkhorn_iters=20,
        _hc_weights=Mock(return_value=x),
        prefill_mhc=Mock(side_effect=[fused, None]),
        _hc_pre_mixes=Mock(return_value=fused[1:]),
    )
    post = Mock(return_value=(x, None))
    monkeypatch.setattr(decoder, "mhc", NS(hc_post_sqrsum=post))
    args = (layer, "ffn", x, x, 1, 2, 3)
    assert decoder.ProducerDecoderLayer._prepare(*args) is fused
    post.assert_not_called()
    assert decoder.ProducerDecoderLayer._prepare(*args) == fused
    post.assert_called_once_with(x, x, 1, 2)
    layer._hc_pre_mixes.assert_called_once()


def test_wo_a_does_not_mutate_consumer_quantization(monkeypatch):
    from vllm_iluvatar.model_executor.layers.quantization.backends.grouped_bmm.deepseek_v4_wo_a import (
        IluDeepseekV41Fp8GroupedInt8Method,
    )

    forced = object.__new__(IluDeepseekV41Fp8GroupedInt8Method)
    quant = object.__new__(quantization.IluDeepseekV41FP8Config)
    base = Mock(side_effect=[forced, "skipped", forced, forced])
    quant.get_quant_method = base
    config = NS(quant_config=quant)
    monkeypatch.setitem(
        vars(quantization.envs), "VLLM_ILU_DS41_IVCORE30_FP8_WOA_INT8", False
    )
    monkeypatch.setattr(
        quantization, "IluDeepseekV41Bf16DequantLinearMethod", lambda cfg: "bf16"
    )
    with patch(
        "vllm_iluvatar.model_executor.layers.quantization.ilu_runtime.config.resolve_ilu_runtime_method",
        side_effect=[None, "runtime"],
    ):
        local = quantization.producer_config(config)
        assert local is not config and local.quant_config is not quant
        select = local.quant_config.get_quant_method
        assert select(None, "attn.wo_a") == "bf16"
        assert select(None, "attn.wo_a") == "skipped"
        assert select(None, "attn.wo_a") == "runtime"
        assert select(None, "attn.wo_b") is forced
        assert quant.get_quant_method is base
        monkeypatch.setitem(
            vars(quantization.envs), "VLLM_ILU_DS41_IVCORE30_FP8_WOA_INT8", True
        )
        assert quantization.producer_config(config) is config


def test_moe_binds_after_weights_and_respects_prequant():
    compute = object.__new__(moe.IxMMFP4FP8Backend)
    original = Mock(return_value="original")
    compute.run_standard = original
    quant = NS(_bind_compute=lambda layer: setattr(quant, "_compute", compute))
    kernels = Mock()
    moe.bind_moe(NS(_quant_method=NS(old_quant_method=quant)), kernels)
    assert compute.run_standard is original
    quant._bind_compute(None)
    assert compute.run_standard is not original
    for mapped, pre in [(None, object()), (object(), None)]:
        assert (
            compute.run_standard(
                None, None, None, None, mapped, workspace=None, quantized_input=pre
            )
            == "original"
        )
    kernels.maybe_prefill_moe_expand_fp8.assert_not_called()


@pytest.mark.parametrize("accept", [True, False])
def test_moe_b1_expansion_and_gather(monkeypatch, accept):
    x = torch.empty((512, 5120), device="meta", dtype=torch.bfloat16)
    ids = torch.empty((512, 6), device="meta", dtype=torch.int32)
    native = Mock(return_value=(x, 2))
    kernels = NS(
        maybe_prefill_moe_expand_fp8=Mock(return_value=(x, 1) if accept else None)
    )
    ops = NS(
        moe_compute_token_index_ep_group_layout=Mock(return_value=(11, 22, 33)),
        moe_expand_input_dynamic_scaled_fp8=native,
        moe_gather_output_reduce_sum=Mock(return_value="out"),
    )
    monkeypatch.setattr(moe, "ops", ops)
    compute = NS(
        config=NS(activation="silu"),
        local_num_experts=16,
        hidden=5120,
        intermediate=2,
        _decode_mode=Mock(return_value=0),
        gemm=Mock(),
        _activation_quant=Mock(return_value=(x, 3)),
        output_scale=1.0,
    )
    weights = NS(w2_weight=torch.empty(1, 1))
    assert (
        moe._run(compute, kernels, None, x, weights, ids, ids, None, workspace=Mock())
        == "out"
    )
    kernels.maybe_prefill_moe_expand_fp8.assert_called_once_with(x, 11, 22, 6, None)
    assert native.call_count == int(not accept)
    assert [c.args[2] for c in compute.gemm.call_args_list] == [1 if accept else 2, 3]


def test_alternate_schedule_preserves_shared_metadata(monkeypatch):
    ordinary = [object() for _ in range(8)]
    md = NS(
        num_decodes=0,
        num_prefills=1,
        pcp_world_size=1,
        block_table=object(),
        prefill=NS(chunks=ordinary),
    )
    monkeypatch.setattr(
        indexer.IluDeepseekV41IndexerMetadataBuilder, "build", lambda *a: md
    )
    monkeypatch.setitem(vars(indexer.envs), "VLLM_SPARSE_INDEXER_MAX_LOGITS_MB", 64)
    builder = object.__new__(indexer.ProducerIndexerBuilder)
    builder.compress_ratio = 2
    builder.max_prefill_buffer_size = 131072
    builder.build_one_prefill_chunk = Mock(return_value="optimized")
    common = NS(
        query_start_loc_cpu=torch.tensor([0, 2048]),
        seq_lens_cpu_upper_bound=torch.tensor([131072]),
    )
    built = builder.build(0, common)
    assert built.prefill.chunks is ordinary
    assert built.prefill.producer_chunks == ["optimized"]
    assert builder.build_one_prefill_chunk.call_args.args[1] == slice(0, 2048)
