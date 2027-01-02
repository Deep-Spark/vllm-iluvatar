# SPDX-License-Identifier: Apache-2.0
"""Exercise producer instance wiring without allocating device weights."""

from types import SimpleNamespace as NS
from unittest.mock import Mock, patch

import pytest
import torch

from tests.conftest import requires_corex30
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
    first._lookup(1, 2, uva_prefetch=True)
    original.assert_not_called()
    first._lookup(3, 4, uva_prefetch=True)
    original.assert_called_once_with(3, 4, uva_prefetch=True)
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


@pytest.mark.parametrize(
    "enabled,available", [(False, True), (True, False), (True, True)]
)
def test_w2_v2_binds_only_selected_instance(monkeypatch, enabled, available):
    import sys

    from vllm_iluvatar.model_executor.layers.fused_moe.experts.ilu_ixmm_w4a8 import (
        IxMMW4A8Backend,
    )

    kernel = Mock()
    monkeypatch.setitem(
        sys.modules,
        "ixmm.gemm.i4_i8_fp16",
        NS(gemm_i4_i8_fp16_graph_group_v2=kernel) if available else NS(),
    )
    compute = object.__new__(IxMMW4A8Backend)
    compute.selection = NS(layout="NN")
    original = compute.gemm = Mock(return_value="base")
    quant = NS(_bind_compute=Mock(), _compute=compute)
    moe.bind_moe(NS(_quant_method=quant), None, w2_v2=enabled)
    quant._bind_compute()
    if not enabled or not available:
        assert compute.gemm is original
        return
    x = Mock(is_cuda=True, ndim=2, shape=(4095, 256), dtype=torch.int8, device="cuda")
    output = Mock(dtype=torch.bfloat16, device=x.device)
    weights = NS(w2_weight=object(), w2_weight_scale=torch.ones(2, 1, 8))
    scale = torch.ones(4096, 1)
    assert compute.gemm(weights, x, scale, "w2", 11, output) == "base"
    x.shape = (4096, 256)
    assert compute.gemm(weights, x, scale, "w13", 11, output) == "base"
    assert compute.gemm(weights, x, scale, "w2", 11) == "base"
    kernel.assert_not_called()
    assert compute.gemm(weights, x, scale, "w2", 11, output) is output
    args = kernel.call_args.args
    assert args[0] is x and args[1] is weights.w2_weight
    assert args[2].shape == (4096,) and args[3].shape == (2, 8)
    assert args[4:] == (11, output)
    kernel.side_effect = RuntimeError("launch")
    with pytest.raises(RuntimeError, match="launch"):
        compute.gemm(weights, x, scale, "w2", 11, output)
    assert original.call_count == 3


@pytest.mark.parametrize(
    "enabled,available", [(False, True), (True, False), (True, True)]
)
def test_online_nn_w2_selection(monkeypatch, enabled, available):
    from vllm_iluvatar.model_executor.layers.quantization.ilu_runtime.moe.mxfp4_to_w4a8_nn import (
        IluMxfp4ToW4A8NNMoEMethod,
    )

    quant = object.__new__(IluMxfp4ToW4A8NNMoEMethod)
    quant.gemm2_info = NS(get_pad_n=lambda: 512)
    original = quant._group_gemm = Mock(return_value="base")
    kernel = Mock()
    monkeypatch.setattr(moe, "_w2_kernel", lambda: kernel if available else None)
    moe.bind_moe(NS(_quant_method=NS(old_quant_method=quant)), None, w2_v2=enabled)
    if not enabled or not available:
        assert quant._group_gemm is original
        return

    x = Mock(is_cuda=True, ndim=2, shape=(4096, 256), dtype=torch.int8, device="cuda")
    args = (x, torch.ones(4096), object(), torch.ones(2, 1, 512), object(), 4096)
    info = quant.gemm2_info
    assert quant._group_gemm(object(), *args, torch.bfloat16) == "base"
    assert quant._group_gemm(info, *args, torch.float16) == "base"
    assert quant._group_gemm(info, *args, torch.bfloat16, object()) == "base"
    kernel.assert_not_called()
    with patch.object(torch, "empty", return_value=object()) as allocate:
        out = quant._group_gemm(info, *args, torch.bfloat16)
    allocate.assert_called_once_with((4096, 512), device=x.device, dtype=torch.bfloat16)
    assert out is allocate.return_value
    assert kernel.call_args.args[-1] is out
    assert kernel.call_args.args[3].shape == (2, 512)


@pytest.mark.parametrize(
    "tokens,w13_v2,w2_v2",
    [
        (1024, False, True),
        (2047, False, True),
        (2048, False, False),
        (2049, False, True),
        (2560, False, True),
        (3072, False, True),
        (4095, False, True),
        (4096, False, False),
        (4097, False, True),
        (9215, False, True),
        (9216, False, True),
        (10495, False, True),
        (10496, True, True),
        (10752, True, True),
        (10753, False, True),
    ],
)
def test_adaptive_nn_selection(monkeypatch, tokens, w13_v2, w2_v2):
    from vllm_iluvatar.model_executor.layers.quantization.ilu_runtime.moe.mxfp4_to_w4a8_nn import (
        IluMxfp4ToW4A8NNMoEMethod,
    )

    quant = object.__new__(IluMxfp4ToW4A8NNMoEMethod)
    quant.group_size = -1
    quant.gemm1_info = NS(format_str="NN", get_pad_n=lambda: 4608)
    quant.gemm2_info = NS(format_str="NN", get_pad_n=lambda: 5120)
    original = quant._group_gemm = Mock(return_value="base")
    kernel = Mock()
    monkeypatch.setattr(moe, "_w2_kernel", lambda: kernel)
    moe.bind_moe(NS(_quant_method=quant), None, w2_v2=True, adaptive=True)
    rows = tokens * 6
    for info, shape, expected in (
        (quant.gemm1_info, (384, 5120, 2304), w13_v2),
        (quant.gemm2_info, (384, 2304, 2560), w2_v2),
    ):
        x = Mock(is_cuda=True, ndim=2, shape=(rows, shape[1]), dtype=torch.int8)
        weight = NS(shape=shape, ndim=3, dtype=torch.int8, data_ptr=lambda: 0)
        scale = torch.ones(rows)
        args = (info, x, scale, weight, Mock(), Mock(), rows, torch.bfloat16)
        out = object()
        with patch.object(torch, "empty", return_value=out):
            result = quant._group_gemm(*args)
        if expected:
            assert result is out and kernel.call_args.args[1] is weight
            original.assert_not_called()
        else:
            assert result == "base"
            original.assert_called_once()
            kernel.assert_not_called()
        kernel.reset_mock()
        original.reset_mock()


def test_adaptive_backend_keeps_v4_fc1(monkeypatch):
    from vllm_iluvatar.model_executor.layers.fused_moe.experts import ilu_ixmm_w4a8

    kernel = Mock()
    monkeypatch.setattr(moe, "_w2_kernel", lambda: kernel)
    compute = object.__new__(ilu_ixmm_w4a8.IxMMW4A8Backend)
    compute.selection = NS(layout="NN")
    compute.gemm = Mock(return_value="base")
    moe._bind_w2(compute, adaptive=True)
    weight = NS(shape=(384, 5120, 2304))
    weights = NS(w13_weight=weight, w13_weight_scale=Mock())
    x = Mock(is_cuda=True, ndim=2, shape=(10752 * 6, 5120), dtype=torch.int8)
    out = Mock(dtype=torch.bfloat16, device=x.device)
    monkeypatch.setattr(ilu_ixmm_w4a8, "is_v4_weight", lambda w: w is weight)
    assert compute.gemm(weights, x, Mock(), "w13", 11, out) == "base"
    kernel.assert_not_called()
    monkeypatch.setattr(ilu_ixmm_w4a8, "is_v4_weight", lambda w: False)
    assert compute.gemm(weights, x, Mock(), "w13", 11, out) is out
    assert kernel.call_args.args[1] is weight


def test_adaptive_w13_excludes_packed_or_sharded_weights():
    rows = 10752 * 6
    for shape in [(384, 9, 5120, 256), (48, 5120, 2304)]:
        assert not moe._use_v2("w13", rows, NS(shape=shape), True)
    full = NS(shape=(384, 5120, 2304))
    assert not moe._use_v2("w13", rows, full, False)
    assert not moe._use_v2("w13", rows - 1, full, True)


def test_wo_slim_wheel_and_mixed_decode_keep_original():
    original = Mock(return_value="base")
    attn = NS(
        _project_attention_output=original,
        _uses_fused_inverse_rope=lambda: False,
        _uses_prefill_fp8_o_proj=lambda _: True,
        _num_decode_tokens=lambda _: 1,
    )
    attention.bind_wo(attn, NS())
    assert attn._project_attention_output is original
    ops = Mock()
    attention.bind_wo(attn, ops)
    assert attn._project_attention_output(torch.empty(256), None) == "base"
    ops.maybe_prefill_inv_rope_grouped_fp8_quant.assert_not_called()


@requires_corex30
def test_w2_v2_group_layout_and_per_channel_scales():
    from vllm_iluvatar.model_executor.layers.fused_moe.experts.ilu_ixmm_w4a8 import (
        IxMMW4A8Backend,
    )

    ixmm = pytest.importorskip("ixmm.gemm.i4_i8_fp16")
    if not hasattr(ixmm, "gemm_i4_i8_fp16_graph_group_v2"):
        pytest.skip("requires grouped W4A8 V2")
    compute = object.__new__(IxMMW4A8Backend)
    compute.selection = NS(layout="NN")
    compute.gemm = Mock(side_effect=AssertionError("unexpected fallback"))
    moe._bind_w2(compute)

    m, k, n = 4096, 256, 512
    layout = torch.tensor(
        [[0, 1024, 1], [1024, m, 0]], dtype=torch.int32, device="cuda"
    )
    x = torch.ones((m, k), dtype=torch.int8, device="cuda")
    scale = torch.ones(m, device="cuda")
    scale[::2] = 0.25
    logical = torch.ones((2, k, n), dtype=torch.int8, device="cuda")
    logical[1].fill_(-2)
    ws = torch.ones((2, n), device="cuda")
    ws[:, 1::2] = 0.5
    weights = NS(w2_weight=ixmm.preswizzle_w4a8_weight(logical), w2_weight_scale=ws)
    out = torch.empty((m, n), dtype=torch.bfloat16, device="cuda")
    assert compute.gemm(weights, x, scale, "w2", layout, out) is out
    expected = k * scale[:, None] * ws[0]
    expected[:1024].mul_(-2)
    torch.testing.assert_close(out, expected.bfloat16(), atol=0, rtol=0)

    from vllm_iluvatar.model_executor.layers.quantization.ilu_runtime.moe.mxfp4_to_w4a8_nn import (
        IluMxfp4ToW4A8NNMoEMethod,
    )

    quant = object.__new__(IluMxfp4ToW4A8NNMoEMethod)
    quant.gemm2_info = NS(get_pad_n=lambda: n)
    quant._group_gemm = Mock(side_effect=AssertionError("unexpected NN fallback"))
    moe.bind_moe(NS(_quant_method=quant), None, w2_v2=True)
    actual = quant._group_gemm(
        quant.gemm2_info, x, scale, weights.w2_weight, ws[:, None], layout, m, out.dtype
    )
    torch.testing.assert_close(actual, out, atol=0, rtol=0)


@pytest.mark.parametrize(
    "changes",
    [
        {},
        {"kv_connector": "MultiConnector"},
        {"kv_connector": "IluNixlPushConnector"},
        {"is_kv_consumer": True},
        {"is_kv_producer": False},
        {"data_parallel_size": 4},
        {"tensor_parallel_size": 2},
        {"pipeline_parallel_size": 2},
        {"enable_expert_parallel": False},
        {"ivcore30": False},
        {"model_type": "other"},
    ],
)
def test_native_offload_lookup_is_scoped(changes):
    kv = {
        "kv_connector": "OffloadingConnector",
        "is_kv_producer": True,
        "is_kv_consumer": False,
    }
    parallel = {
        "data_parallel_size": 8,
        "tensor_parallel_size": 1,
        "pipeline_parallel_size": 1,
        "enable_expert_parallel": True,
    }
    for fields in (kv, parallel):
        fields.update((k, changes[k]) for k in fields.keys() & changes.keys())
    config = NS(
        kv_transfer_config=NS(**kv),
        parallel_config=NS(**parallel),
        model_config=NS(
            hf_text_config=NS(model_type=changes.get("model_type", "deepseek_v41"))
        ),
    )
    original = Mock()
    embedding = NS(_lookup=original)
    with (
        patch(
            "vllm_iluvatar.ilu_util.arch.is_ivcore30",
            return_value=changes.get("ivcore30", True),
        ),
        patch.object(prefill, "load_kernels") as load,
    ):
        engram.maybe_bind_offload_lookup(embedding, config)
        if changes:
            load.assert_not_called()
            assert embedding._lookup is original
        else:
            load.assert_called_once_with(None, engram_only=True)
            assert embedding._lookup is not original


def test_producer_fast_qkv_delegation_and_quantize_query_passthrough():
    from vllm_iluvatar.models.deepseek_v41.perf.ivcore30.producer import (
        attention as prod_attn,
    )

    q = torch.empty((64, 64, 512), dtype=torch.bfloat16)
    kv = torch.empty((64, 512), dtype=torch.bfloat16)
    pos = torch.arange(64, dtype=torch.int64)
    swa = NS(num_decode_tokens=0, num_prefills=1, slot_mapping=torch.arange(64))
    attn = NS(
        swa_cache_layer=NS(prefix="swa", kv_cache=torch.empty((1,))),
        kv_cache_dtype="fp8_e4m3",
        kv_scale=torch.ones(1),
        cos_sin=torch.empty((128, 64)),
        _q_fp8_pt=torch.empty((64, 64, 512)),
        _q_scale_pt=torch.empty((64, 64)),
        _padded_insert_slots=lambda sm, n: sm,
    )
    ops = NS(maybe_prefill_qwrite=Mock(return_value=True))
    orig = Mock(return_value="orig_out")

    # 1) FAST_QKV enabled -> delegates to original (skips slower prefill_qwrite.so)
    with (
        patch.object(
            prod_attn, "_dp8_fast_ops_if_enabled", return_value=NS(FAST_QKV=True)
        ),
        patch.object(prod_attn.envs, "VLLM_ILU_V41_FUSED_Q_QUANT", True),
    ):
        res = prod_attn._insert(attn, ops, orig, q, kv, pos, {"swa": swa})
        assert res == "orig_out"
        ops.maybe_prefill_qwrite.assert_not_called()
        orig.assert_called_once_with(q, kv, pos, {"swa": swa})

    # 2) quantize_query=False -> passes kwarg through to original
    orig.reset_mock()
    res2 = prod_attn._insert(
        attn, ops, orig, q, kv, pos, {"swa": swa}, quantize_query=False
    )
    assert res2 == "orig_out"
    orig.assert_called_once_with(q, kv, pos, {"swa": swa}, quantize_query=False)

    # 3) FAST_QKV disabled -> uses ops.maybe_prefill_qwrite
    orig.reset_mock()
    with (
        patch.object(
            prod_attn, "_dp8_fast_ops_if_enabled", return_value=NS(FAST_QKV=False)
        ),
        patch.object(prod_attn.envs, "VLLM_ILU_V41_FUSED_Q_QUANT", True),
    ):
        res3 = prod_attn._insert(attn, ops, orig, q, kv, pos, {"swa": swa})
        assert res3 is q
        ops.maybe_prefill_qwrite.assert_called_once()
        orig.assert_not_called()


def test_producer_wo_fp8_cache_reuse():
    from vllm_iluvatar.models.deepseek_v41.perf.ivcore30.producer import wo as prod_wo

    tokens = 256
    dev = torch.device("cpu")
    attn_out = NS(
        shape=(tokens, 64, 512),
        is_cuda=True,
        device=dev,
        new_empty=lambda shape: torch.zeros(shape, dtype=torch.bfloat16),
    )
    pos = torch.arange(tokens, dtype=torch.int64)
    cached_g = torch.zeros((8, tokens, 4096), dtype=torch.float8_e4m3fn)
    cached_s = torch.ones((8, tokens), dtype=torch.float32)
    attn = NS(
        hidden_size=5120,
        n_local_groups=8,
        cos_sin=torch.empty((512, 64)),
        _uses_fused_inverse_rope=lambda: False,
        _uses_prefill_fp8_o_proj=lambda t: True,
        _num_decode_tokens=lambda t: 0,
        wo_a=NS(
            prefill_bmm_b_fp8=torch.empty((8, 1024, 4096), dtype=torch.float8_e4m3fn),
            prefill_bmm_bs=torch.ones((8, 1024), dtype=torch.float32),
        ),
        wo_b=NS(
            weight=torch.empty((5120, 8192), dtype=torch.float8_e4m3fn),
            weight_scale_inv=torch.ones((5120,), dtype=torch.float32),
            bias=None,
            reduce_results=False,
        ),
        _prefill_fp8_o_proj_cache=(cached_g, cached_s),
    )
    inverse = Mock(side_effect=AssertionError("should reuse cached fp8"))
    packed = (
        torch.empty((tokens, 8192), dtype=torch.float8_e4m3fn),
        torch.ones((tokens,), dtype=torch.float32),
    )
    transpose = Mock(return_value=packed)
    original = Mock()
    final_out = torch.zeros((tokens, 5120), dtype=torch.bfloat16)
    with patch.object(
        prod_wo.ixfshared, "fp8_per_channel_mm", side_effect=[None, final_out]
    ) as mm:
        out = prod_wo._project(attn, inverse, transpose, original, attn_out, pos)
        assert out is final_out
        assert attn._prefill_fp8_o_proj_cache is None
        inverse.assert_not_called()
        transpose.assert_called_once()
        assert mm.call_count == 2
        first_args = mm.call_args_list[0].args
        assert first_args[0] is cached_g
        assert first_args[2] is cached_s


def test_standalone_producer_rejects_non_dsv41_model(monkeypatch):
    monkeypatch.setenv("VLLM_ILU_DSV41_STANDALONE_PRODUCER", "1")
    kv = NS(is_kv_producer=True, is_kv_consumer=False)
    other_cfg = NS(
        model_config=NS(
            hf_config=NS(model_type="qwen2"), architectures=["Qwen2ForCausalLM"]
        ),
        parallel_config=NS(pipeline_parallel_size=4),
        kv_transfer_config=kv,
    )
    with (
        patch("vllm_iluvatar.ilu_util.arch.is_ivcore30", return_value=True),
        patch(
            "vllm_iluvatar.ilu_patch.dsv41_utils.is_ilu_dsv41_model_config",
            return_value=False,
        ),
    ):
        assert prefill.producer_enabled(other_cfg) is False
    with (
        patch("vllm_iluvatar.ilu_util.arch.is_ivcore30", return_value=True),
        patch(
            "vllm_iluvatar.ilu_patch.dsv41_utils.is_ilu_dsv41_model_config",
            return_value=True,
        ),
    ):
        assert prefill.producer_enabled(other_cfg) is True


def test_producer_indexer_old_lib_avoids_overmerging(monkeypatch):
    monkeypatch.setattr(indexer, "_indexer_max_context", lambda: 131072)
    seq = torch.tensor([262144], dtype=torch.int32)
    qlen = torch.tensor([8192], dtype=torch.int32)
    # Old ds4.1f (131072 cap) delegates directly to baseline split_indexer_prefill_chunks
    chunks_old = indexer.ProducerIndexerBuilder.split_prefill_chunks(
        seq, qlen, 16384, 512 << 20
    )
    baseline = indexer.split_indexer_prefill_chunks(seq, qlen, 16384, 512 << 20)
    assert chunks_old == baseline
    assert len(chunks_old) > 1

    # New ds4.1f (274432 cap) merges single-request Q=8192 into 1 chunk
    monkeypatch.setattr(indexer, "_indexer_max_context", lambda: 274432)
    chunks_new = indexer.ProducerIndexerBuilder.split_prefill_chunks(
        seq, qlen, 16384, 512 << 20
    )
    assert chunks_new == [(slice(0, 1), slice(0, 8192))]
