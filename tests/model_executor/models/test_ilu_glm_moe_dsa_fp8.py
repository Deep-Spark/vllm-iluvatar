# SPDX-License-Identifier: Apache-2.0
"""GLM-5.2 official-FP8 weight streaming and draft-head regressions."""

from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

from vllm_iluvatar.models.glm_moe_dsa.fp8_model import (
    _consumer_quant_method,
    _consumes_int8_tuple,
    dequant_indexer_wk,
)

_WK = "model.layers.0.self_attn.indexer.wk.weight"
_SCALE = "model.layers.0.self_attn.indexer.wk.weight_scale_inv"


def _fp8_ones(n: int = 128, k: int = 256) -> torch.Tensor:
    return torch.ones(n, k, dtype=torch.float8_e4m3fn)


def _block_scale(n: int = 128, k: int = 256, value: float = 0.5) -> torch.Tensor:
    return torch.full(((n + 127) // 128, (k + 127) // 128), value, dtype=torch.float32)


def test_dequant_indexer_wk_folds_scale_in_either_order():
    weight = _fp8_ones()
    scale = _block_scale()
    other = torch.tensor(1.0)

    weight_first = dict(
        dequant_indexer_wk(
            [
                (_WK, weight),
                (_SCALE, scale),
                ("other", other),
            ]
        )
    )
    scale_first = dict(
        dequant_indexer_wk(
            [
                (_SCALE, scale),
                (_WK, weight),
                ("other", other),
            ]
        )
    )

    assert set(weight_first) == {_WK, "other"}
    assert set(scale_first) == {_WK, "other"}
    assert weight_first["other"] is other
    torch.testing.assert_close(weight_first[_WK], scale_first[_WK])
    torch.testing.assert_close(
        weight_first[_WK],
        torch.full((128, 256), 0.5, dtype=torch.bfloat16),
    )


def test_dequant_indexer_wk_passes_through_bf16_wk():
    bf16 = torch.ones(4, 4, dtype=torch.bfloat16)
    out = dict(dequant_indexer_wk([(_WK, bf16)]))
    assert out[_WK] is bf16


def test_dequant_indexer_wk_rejects_unpaired_scale():
    with pytest.raises(ValueError, match="unpaired indexer.wk"):
        list(dequant_indexer_wk([(_SCALE, _block_scale())]))


@pytest.mark.parametrize("draft", [False, True])
@pytest.mark.parametrize("use_fp8", [False, True])
def test_indexer_rows_swapped_once_by_loader(monkeypatch, draft, use_fp8):
    from vllm_iluvatar.models.glm_moe_dsa import model, mtp

    cls = mtp.IluGlmMoeDsaMTP if draft else model.IluGlmMoeDsaModel
    module = cls.__new__(cls)
    torch.nn.Module.__init__(module)
    module.config = SimpleNamespace(
        num_hidden_layers=1,
        num_nextn_predict_layers=1,
        n_routed_experts=1,
        index_head_dim=128,
    )
    module.indexer = SimpleNamespace(use_fp8_indexer=use_fp8)
    if draft:
        monkeypatch.setattr(
            mtp, "fused_moe_make_expert_params_mapping", lambda *a, **kw: []
        )
        module.model = SimpleNamespace(mtp_start_layer_idx=1, num_mtp_layers=1)
    else:
        module.get_expert_mapping = lambda: []
    src = ("model.layers.1." if draft else "layers.0.") + "self_attn.indexer."
    dst = src.replace("layers.1.", "layers.1.mtp_block.")
    rows = torch.arange(256, dtype=torch.float32)
    weights = {
        "wq_b.weight": rows[:, None],
        "wq_b.weight_scale_inv": rows,
        "k_norm.bias": rows[:128],
    }
    params = {
        dst + k: torch.nn.Parameter(torch.empty_like(v), requires_grad=False)
        for k, v in weights.items()
    }
    wk = torch.nn.Parameter(
        torch.empty(128, 1, dtype=torch.bfloat16), requires_grad=False
    )

    def load_wk(param, value, shard):
        assert shard == 0
        param.data.copy_(value)

    wk.weight_loader = load_wk
    params[dst + "wk_weights_proj.weight"] = wk
    module.named_parameters = lambda: iter(params.items())
    weights["wk.weight"] = rows[:128, None].bfloat16()
    loaded = module.load_weights(
        dequant_indexer_wk((src + k, v) for k, v in weights.items())
    )
    assert loaded == params.keys()
    for name, value in weights.items():
        expected = value[torch.arange(value.shape[0]) ^ 64] if use_fp8 else value
        torch.testing.assert_close(
            params[dst + name.replace("wk.", "wk_weights_proj.")],
            expected,
            rtol=0,
            atol=0,
        )


def test_dense_w4a8_only_selects_exact_projection_suffixes(monkeypatch):
    from vllm_iluvatar.models.glm_moe_dsa.perf import projections

    monkeypatch.setenv("VLLM_ILU_GLM_DENSE_W4A8_TARGETS", "o_proj, q_b_proj")
    monkeypatch.setenv("VLLM_ILU_GLM_DENSE_W4A8_GROUP_SIZE", "0")
    monkeypatch.setenv("VLLM_ILU_GLM_DENSE_W4A8_PANEL4D", "1")
    layers = torch.nn.ModuleList([torch.nn.Module() for _ in range(3)])
    for layer, name in zip(layers, ("o_proj", "q_b_proj", "other_o_proj")):
        layer.prefix = "model.layers.0.self_attn." + name
    projections.configure_dense_w4a8(layers)
    assert layers[0]._ilu_dense_w4a8_config == (0, True)
    assert layers[1]._ilu_dense_w4a8_config == (0, True)
    assert not hasattr(layers[2], "_ilu_dense_w4a8_config")
    monkeypatch.setenv("VLLM_ILU_GLM_DENSE_W4A8_TARGETS", "q_b_proj")
    monkeypatch.setenv("VLLM_ILU_GLM_DENSE_W4A8_GROUP_SIZE", "128")
    other = torch.nn.Module()
    other.prefix = layers[1].prefix
    projections.configure_dense_w4a8(other)
    assert other._ilu_dense_w4a8_config == (128, True)
    assert layers[1]._ilu_dense_w4a8_config == (0, True)


def test_dense_w4a8_validation_rejects_mismatched_scales_and_group_sizes():
    from vllm_iluvatar.model_executor.layers.quantization.common.dense_w4a8 import (
        should_convert_dense_w4a8,
    )

    class _FakeCudaTensor:
        def __init__(self, shape):
            self.shape = shape
            self.ndim = len(shape)
            self.is_cuda = True

        def numel(self):
            total = 1
            for dim in self.shape:
                total *= dim
            return total

    layer = SimpleNamespace(
        weight=_FakeCudaTensor((256, 256)),
        weight_block_size=(128, 128),
        weight_scale_inv=_FakeCudaTensor((2, 2)),
    )
    assert should_convert_dense_w4a8(layer, 0)
    assert should_convert_dense_w4a8(layer, 128)
    assert not should_convert_dense_w4a8(layer, 512)
    with pytest.raises(ValueError, match="group size"):
        should_convert_dense_w4a8(layer, 64)

    bad_scale = SimpleNamespace(
        weight=_FakeCudaTensor((256, 256)),
        weight_block_size=(128, 128),
        weight_scale_inv=_FakeCudaTensor((1, 2)),
    )
    assert not should_convert_dense_w4a8(bad_scale, 0)

    chan_layer = SimpleNamespace(
        weight=_FakeCudaTensor((256, 256)),
        weight_scale=_FakeCudaTensor((2,)),
        logical_widths=[128, 128],
    )
    assert should_convert_dense_w4a8(chan_layer, 0)
    bad_chan = SimpleNamespace(
        weight=_FakeCudaTensor((256, 256)),
        weight_scale=_FakeCudaTensor((3,)),
        logical_widths=[128, 128],
    )
    assert not should_convert_dense_w4a8(bad_chan, 0)


class _Scheme:
    pass


class _RoutedExperts:
    def __init__(self, quant_method):
        self.quant_method = quant_method


class _MoERunner:
    """Shaped like ``FusedMoEFactory``'s return value."""

    def __init__(self, quant_method):
        self.routed_experts = _RoutedExperts(quant_method)

    @property
    def _quant_method(self):
        return self.routed_experts.quant_method


def test_moe_runner_keeps_its_method_on_routed_experts():
    """The structural fact ``_consumer_quant_method`` exists to handle.

    A ``MoERunner`` exposes the method only as ``_quant_method``; reading
    ``quant_method`` off the runner yields ``None`` and would disarm the fused
    RMSNorm+INT8 path for every MoE layer.
    """
    from vllm.model_executor.layers.fused_moe.runner.moe_runner import MoERunner

    assert isinstance(getattr(MoERunner, "_quant_method", None), property)
    assert not isinstance(getattr(MoERunner, "quant_method", None), property)


def test_consumer_quant_method_resolves_through_moe_runner():
    from vllm_iluvatar.model_executor.layers.quantization.backends.w4a8.nn_moe import (
        IluW4A8NNMoEMethod,
    )

    method = object.__new__(IluW4A8NNMoEMethod)
    assert _consumer_quant_method(_MoERunner(method)) is method
    assert _consumes_int8_tuple(_MoERunner(method))


def test_consumes_int8_tuple_false_for_other_moe_method():
    assert not _consumes_int8_tuple(_MoERunner(object()))


def test_consumer_quant_method_refuses_to_guess():
    with pytest.raises(RuntimeError, match="exposes no quant_method"):
        _consumer_quant_method(_Scheme())


def test_consumes_int8_tuple_accepts_w8a8_linear_scheme():
    from vllm_iluvatar.model_executor.layers.quantization.compressed_tensors.schemes import (  # noqa: E501
        IluCompressedTensorsW8A8Int8,
    )

    linear = _Scheme()
    linear.scheme = object.__new__(IluCompressedTensorsW8A8Int8)
    # No quant_method on purpose: the scheme alone must settle it.
    assert _consumes_int8_tuple(linear)


def _draft_with_head(head, proxy, processor):
    from vllm_iluvatar.models.glm_moe_dsa.fp8_mtp import IluGlmMoeDsaFp8MTP

    draft = object.__new__(IluGlmMoeDsaFp8MTP)
    torch.nn.Module.__init__(draft)
    predictor = object.__new__(draft.predictor_cls)
    torch.nn.Module.__init__(predictor)
    draft.model = predictor
    predictor.mtp_start_layer_idx = 78
    predictor.num_mtp_layers = 1
    shared = torch.nn.ReLU()
    shared.head = head
    layer = object.__new__(predictor.predictor_layer_cls)
    torch.nn.Module.__init__(layer)
    layer.shared_head = shared
    layer._fp8_head_proxy = proxy
    predictor.layers = torch.nn.ModuleDict({"78": layer})
    predictor.logits_processor = processor
    return draft


@pytest.mark.parametrize(
    "use_proxy,head_dtype,expect_proxy",
    [
        (True, None, True),
        (True, torch.bfloat16, True),
        (True, torch.float32, False),
        (False, None, False),
    ],
)
@pytest.mark.parametrize("tg300", [False, True])
def test_draft_greedy_uses_logits_head_and_final_norm(
    monkeypatch, tg300, use_proxy, head_dtype, expect_proxy
):
    from vllm_iluvatar.models.glm_moe_dsa import mtp

    monkeypatch.setattr(mtp, "is_ivcore30", lambda: tg300)
    head = object()
    proxy = object() if use_proxy else None
    processor = Mock(head_dtype=head_dtype)
    draft = _draft_with_head(head, proxy, processor)
    x = torch.tensor([[-1, 2]], dtype=torch.bfloat16)
    assert draft.get_top_tokens(x) is processor.get_top_tokens.return_value
    processor.assert_not_called()
    assert draft.compute_logits(x) is processor.return_value
    for call in (processor.get_top_tokens, processor):
        call.assert_called_once()
        actual_head, normalized = call.call_args.args
        assert actual_head is (proxy if expect_proxy else head)
        if tg300:
            # The predictor has already applied the final norm in forward.
            assert normalized is x
        else:
            torch.testing.assert_close(normalized, x.relu())


def test_fp8_mtp_reload_keeps_controller_head_and_storage(monkeypatch):
    from types import SimpleNamespace

    from vllm_iluvatar.models.glm_moe_dsa import fp8_mtp as mtp

    # Exercise the actual loader and proxy on CPU. Only the checkpoint reader,
    # accelerator eligibility and native quantizer are stand-ins.
    def read_checkpoint(self, weights):
        for name, value in weights:
            head.weight = SimpleNamespace(
                is_cuda=value.device.type != "meta",
                dtype=value.dtype,
                device=value.device,
                shape=value.shape,
                ndim=value.ndim,
                detach=value.detach,
            )
            return {name}
        raise AssertionError("empty checkpoint")

    def quantize(value):
        return value.clone(), value.float().amax(dim=-1, keepdim=True)

    monkeypatch.setattr(mtp.IluGlmMoeDsaMTP, "load_weights", read_checkpoint)
    monkeypatch.setattr(mtp, "is_ivcore30", lambda: True)
    monkeypatch.setattr(mtp.envs, "VLLM_ILU_GLM_MTP_FP8_LM_HEAD", True)
    monkeypatch.setattr(mtp.ixf_ops, "fp8_per_token_dynamic_scaled", quantize)
    monkeypatch.setattr(mtp, "IluFp8PerChannelOnlineLinearMethod", lambda cfg: cfg)
    head = SimpleNamespace(tp_size=1, shard_indices=(0, 32))
    layer = SimpleNamespace(
        shared_head=SimpleNamespace(head=head), _fp8_head_proxy=None
    )
    draft = mtp.IluGlmMoeDsaFp8MTP.__new__(mtp.IluGlmMoeDsaFp8MTP)
    torch.nn.Module.__init__(draft)
    draft.quant_config = SimpleNamespace()
    draft.model = SimpleNamespace(
        num_mtp_layers=1,
        mtp_start_layer_idx=1,
        layers={"1": layer},
        logits_processor=SimpleNamespace(head_dtype=None),
    )
    source = torch.ones((32, 64), dtype=torch.bfloat16)
    name = "model.layers.1.shared_head.head.weight"
    assert draft.load_weights([(name, source)]) == {name}
    proxy = draft.get_dp_vocab_fp8_head()
    weight, scale = proxy.weight, proxy.weight_scale
    updated = source * 3
    assert draft.load_weights([(name, updated)]) == {name}
    assert draft.get_dp_vocab_fp8_head() is proxy
    assert proxy.weight is weight and proxy.weight_scale is scale
    torch.testing.assert_close(weight, updated)
    torch.testing.assert_close(scale, updated.float().amax(dim=-1))
    # Layerwise transfer can leave the current chunk on meta. Only the
    # finalized materialized head may change the captured buffers.
    materialized = head.weight
    draft.load_weights([(name, source.to("meta"))])
    torch.testing.assert_close(weight, updated)
    with pytest.raises(ValueError, match="not materialized"):
        draft.refresh_fp8_draft_heads()
    head.weight = materialized
    updated.mul_(2)
    draft.refresh_fp8_draft_heads()
    assert draft.get_dp_vocab_fp8_head() is proxy
    torch.testing.assert_close(weight, updated)
    torch.testing.assert_close(scale, updated.float().amax(dim=-1))
    for attr, new in [("tp_size", 2), ("shard_indices", (32, 64))]:
        with monkeypatch.context() as patch:
            patch.setattr(head, attr, new)
            with pytest.raises(ValueError, match="layout changed"):
                draft.load_weights([(name, source)])
    with pytest.raises(ValueError, match="layout changed"):
        draft.load_weights([(name, source.repeat(2, 1))])
    monkeypatch.setattr(mtp.envs, "VLLM_ILU_GLM_MTP_FP8_LM_HEAD", False)
    with pytest.raises(ValueError, match="Cannot disable"):
        draft.load_weights([(name, source)])
    torch.testing.assert_close(weight, updated)
    torch.testing.assert_close(scale, updated.float().amax(dim=-1))


@pytest.mark.parametrize("tokens", [8, 32])
@torch.inference_mode()
def test_draft_fp8_head_preserves_source_and_replays_graph(tokens, default_vllm_config):
    from vllm.model_executor.layers.logits_processor import LogitsProcessor

    from vllm_iluvatar.ilu_util.arch import is_ivcore30
    from vllm_iluvatar.model_executor.layers.quantization.configs.fp8 import (
        IluFp8Config,
    )
    from vllm_iluvatar.models.glm_moe_dsa.fp8_mtp import _Fp8DraftLMHeadProxy

    if not torch.cuda.is_available() or not is_ivcore30():
        pytest.skip("draft FP8 head requires ivcore30")
    torch.manual_seed(92)
    source = torch.randn(256, 6144, device="cuda", dtype=torch.bfloat16)
    before = source.clone()
    processor = LogitsProcessor(256)
    shard = SimpleNamespace(num_org_vocab_padding=0, org_vocab_start_index=0)
    head = SimpleNamespace(weight=source, tp_size=1, shard_indices=shard)
    config = IluFp8Config(
        is_checkpoint_fp8_serialized=True, weight_block_size=[128, 128]
    )
    default_vllm_config.model_config = SimpleNamespace(dtype=torch.bfloat16)
    proxy = _Fp8DraftLMHeadProxy(head, config)
    assert config.weight_block_size == [128, 128]
    assert proxy.shard_indices is shard and proxy.tp_size == 1
    assert head.weight is source and head.weight.dtype == torch.bfloat16
    torch.testing.assert_close(source, before, rtol=0, atol=0)
    weight = proxy.weight.float() * proxy.weight_scale[:, None]
    torch.testing.assert_close(weight, source.float(), rtol=0.063, atol=1e-5)
    x = torch.randn(tokens, 6144, device="cuda", dtype=torch.bfloat16)
    sx = (x.float().abs().amax(-1, keepdim=True) / 448).clamp_min(1e-12)
    qx = (x.float() / sx).clamp(-448, 448).to(torch.float8_e4m3fn)
    reference = (qx.float() * sx) @ weight.T
    for _ in range(3):
        eager = proxy.quant_method.apply(proxy, x)
    torch.cuda.synchronize()
    torch.testing.assert_close(eager.float(), reference, rtol=0.02, atol=0.5)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        captured = proxy.quant_method.apply(proxy, x)
    graph.replay()
    torch.cuda.synchronize()
    torch.testing.assert_close(captured, eager, rtol=0, atol=0)
    addresses = proxy.weight.data_ptr(), proxy.weight_scale.data_ptr()
    head.weight = -2 * source
    proxy.refresh(head)
    assert (proxy.weight.data_ptr(), proxy.weight_scale.data_ptr()) == addresses
    refreshed = proxy.quant_method.apply(proxy, x)
    graph.replay()
    torch.cuda.synchronize()
    assert not torch.equal(eager, refreshed)
    torch.testing.assert_close(captured, refreshed, rtol=0, atol=0)
    torch.testing.assert_close(refreshed.float(), -2 * reference, rtol=0.02, atol=1.0)
    torch.testing.assert_close(source, before, rtol=0, atol=0)

    draft = _draft_with_head(head, proxy, processor)
    draft.get_top_tokens(x)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        ids = draft.get_top_tokens(x)
    for update in (torch.zeros_like(x), torch.randn_like(x)):
        x.copy_(update)
        graph.replay()
        expected = proxy.quant_method.apply(proxy, x).argmax(dim=-1)
        torch.testing.assert_close(ids, expected, rtol=0, atol=0)


def test_fp8_indexer_shared_logits_buf_opt_in_and_weakref_release(monkeypatch):
    import gc

    from vllm_iluvatar.models.glm_moe_dsa import attention as attn_mod
    from vllm_iluvatar.models.glm_moe_dsa.perf import indexer

    ctx: dict[str, object] = {}
    fake_vllm_cfg = SimpleNamespace(
        compilation_config=SimpleNamespace(static_forward_context=ctx)
    )
    monkeypatch.setattr(attn_mod, "get_current_vllm_config", lambda: fake_vllm_cfg)
    cache_cfg = SimpleNamespace(block_size=64)

    # Default (no shared_logits_shape): zero resident logits buffer allocated.
    assert indexer.logits_shape(
        SimpleNamespace(
            scheduler_config=SimpleNamespace(max_num_seqs=32),
            speculative_config=SimpleNamespace(num_speculative_tokens=3),
            compilation_config=SimpleNamespace(max_cudagraph_capture_size=128),
            model_config=SimpleNamespace(max_model_len=4097),
        )
    ) == (160, 4104)
    indexer._BUFFERS.clear()
    c_off = attn_mod.IluGlmMoeDsaIndexerCache(
        head_dim=128,
        dtype=torch.uint8,
        prefix="layer0.k_cache",
        cache_config=cache_cfg,
        shared_logits_shape=None,
    )
    assert c_off.cache_width == 132
    assert c_off.logits_buffer is None
    assert len(indexer._BUFFERS) == 0

    # Opt-in with eager device allocation (before bind_kv_cache / KV profiling)
    # shares one tensor across layers and releases cleanly on unbind / GC.
    c1 = attn_mod.IluGlmMoeDsaIndexerCache(
        head_dim=128,
        dtype=torch.uint8,
        prefix="layer1.k_cache",
        cache_config=cache_cfg,
        shared_logits_shape=(16, 64),
        shared_logits_device=torch.device("cpu"),
    )
    c2 = attn_mod.IluGlmMoeDsaIndexerCache(
        head_dim=128,
        dtype=torch.uint8,
        prefix="layer2.k_cache",
        cache_config=cache_cfg,
        shared_logits_shape=(16, 64),
        shared_logits_device=torch.device("cpu"),
    )
    assert c1.logits_buffer is not None
    assert c1.logits_buffer is c2.logits_buffer
    assert tuple(c1.logits_buffer.shape) == (16, 64)
    assert c1.logits_buffer.dtype == torch.bfloat16
    assert len(indexer._BUFFERS) == 1

    # Unbinding / empty kv_cache detaches logits_buffer; once all holders drop,
    # WeakValueDictionary releases the backing storage.
    c1.bind_kv_cache(torch.tensor([]))
    assert c1.logits_buffer is None
    assert len(indexer._BUFFERS) == 1
    c2.clear_logits_buffer()
    assert c2.logits_buffer is None
    ctx.clear()
    del c1, c2
    gc.collect()
    assert len(indexer._BUFFERS) == 0


def test_glm_moe_bias_dtype_default_isolated_from_opt_in_flags(monkeypatch):
    from vllm_iluvatar.models.glm_moe_dsa import model as glm_model

    cfg = SimpleNamespace(
        hidden_size=64,
        n_routed_experts=8,
        num_experts_per_tok=2,
        moe_intermediate_size=32,
        n_shared_experts=None,
        routed_scaling_factor=1.0,
        hidden_act="silu",
        topk_method="noaux_tc",
        norm_topk_prob=True,
        n_group=1,
        topk_group=1,
        scoring_func="sigmoid",
    )
    pcfg = SimpleNamespace(
        tensor_parallel_size=1,
        data_parallel_size=1,
        enable_expert_parallel=False,
    )

    monkeypatch.setattr(glm_model, "get_tensor_model_parallel_world_size", lambda: 1)
    monkeypatch.setattr(
        glm_model,
        "GateLinear",
        lambda *a, **kw: SimpleNamespace(out_dtype=kw.get("out_dtype")),
    )
    monkeypatch.setattr(glm_model, "FusedMoEFactory", lambda **kw: SimpleNamespace())
    monkeypatch.setattr(glm_model.IluGlmMoeDsaMoE, "init_ep", lambda self: None)

    prev_dtype = torch.get_default_dtype()
    torch.set_default_dtype(torch.bfloat16)
    try:
        monkeypatch.setattr(glm_model, "is_ivcore30", lambda: True)
        monkeypatch.delenv("VLLM_ILU_GLM_IXMM_LL_DECODE", raising=False)
        monkeypatch.delenv("VLLM_ILU_MOE_PACKED_INT8_DECODE", raising=False)
        moe_default = glm_model.IluGlmMoeDsaMoE(cfg, pcfg, quant_config=None)
        assert moe_default.gate.e_score_correction_bias.dtype == torch.bfloat16

        monkeypatch.setenv("VLLM_ILU_GLM_IXMM_LL_DECODE", "1")
        moe_ixmm = glm_model.IluGlmMoeDsaMoE(cfg, pcfg, quant_config=None)
        assert moe_ixmm.gate.e_score_correction_bias.dtype == torch.float32

        monkeypatch.delenv("VLLM_ILU_GLM_IXMM_LL_DECODE", raising=False)
        monkeypatch.setenv("VLLM_ILU_MOE_PACKED_INT8_DECODE", "1")
        moe_packed = glm_model.IluGlmMoeDsaMoE(cfg, pcfg, quant_config=None)
        assert moe_packed.gate.e_score_correction_bias.dtype == torch.float32

        monkeypatch.setattr(glm_model, "is_ivcore30", lambda: False)
        moe_mr = glm_model.IluGlmMoeDsaMoE(cfg, pcfg, quant_config=None)
        assert moe_mr.gate.e_score_correction_bias.dtype == torch.bfloat16
    finally:
        torch.set_default_dtype(prev_dtype)


def test_glm_ixmm_ll_capacities_target_filter_and_draft_isolation(monkeypatch):
    from vllm_iluvatar.model_executor.layers.fused_moe import (
        ilu_ixmm_ll_decode as ixmm_ll,
    )
    from vllm_iluvatar.models.glm_moe_dsa import model as glm_model

    class _StubMLP(torch.nn.Module):
        def __init__(self, **kwargs):
            super().__init__()
            self.tp_size = 1
            self.shared_experts = object()
            self._ixmm_ll_decode_enabled = False
            self.experts = SimpleNamespace(
                routed_experts=SimpleNamespace(),
                moe_config=SimpleNamespace(ep_size=16, pcp_size=1),
            )

    monkeypatch.setattr(glm_model, "is_ivcore30", lambda: True)
    monkeypatch.setenv("VLLM_ILU_GLM_IXMM_LL_DECODE", "1")
    monkeypatch.setattr(
        glm_model, "decode_graph_token_capacities", lambda _cfg, _tp: (4, 8)
    )
    monkeypatch.setattr(
        glm_model.IluGlmMoeDsaDecoderLayer,
        "mla_attention_cls",
        lambda *a, **kw: torch.nn.Identity(),
    )
    monkeypatch.setattr(glm_model, "IluGlmMoeDsaMoE", _StubMLP)
    monkeypatch.setattr(glm_model, "RMSNorm", lambda *a, **kw: torch.nn.Identity())

    hf_cfg = SimpleNamespace(
        hidden_size=64,
        num_hidden_layers=78,
        num_attention_heads=4,
        qk_nope_head_dim=16,
        qk_rope_head_dim=8,
        v_head_dim=16,
        q_lora_rank=16,
        kv_lora_rank=32,
        n_routed_experts=16,
        first_k_dense_replace=3,
        rms_norm_eps=1e-6,
    )
    vllm_cfg = SimpleNamespace(
        model_config=SimpleNamespace(hf_config=hf_cfg),
        cache_config=SimpleNamespace(),
        quant_config=None,
        parallel_config=SimpleNamespace(
            enable_expert_parallel=True,
            data_parallel_size=16,
            expert_placement_strategy="linear",
            use_ubatching=False,
            enable_eplb=False,
        ),
        scheduler_config=SimpleNamespace(max_num_seqs=16),
        compilation_config=SimpleNamespace(cudagraph_capture_sizes=[2, 4, 8, 16]),
        speculative_config=SimpleNamespace(enforce_eager=False),
    )

    # 1) MAX_TOKENS=2 filters target caps (4, 8) to empty -> target NOT enabled.
    monkeypatch.setenv("VLLM_ILU_GLM_IXMM_LL_MAX_TOKENS", "2")
    t_empty = glm_model.IluGlmMoeDsaDecoderLayer(vllm_cfg, prefix="model.layers.5")
    assert not hasattr(t_empty.mlp.experts.routed_experts, ixmm_ll._CAPACITIES_ATTR)
    assert t_empty.mlp._ixmm_ll_decode_enabled is False

    # 2) MAX_TOKENS=4 keeps only (4,) on target (never leaks draft caps 1, 2).
    monkeypatch.setenv("VLLM_ILU_GLM_IXMM_LL_MAX_TOKENS", "4")
    t_partial = glm_model.IluGlmMoeDsaDecoderLayer(vllm_cfg, prefix="model.layers.5")
    assert getattr(t_partial.mlp.experts.routed_experts, ixmm_ll._CAPACITIES_ATTR) == (
        4,
    )
    assert t_partial.mlp._ixmm_ll_decode_enabled is True

    # 3) Draft layer (>= num_hidden_layers) gets draft caps filtered by MAX_TOKENS.
    from vllm_iluvatar.models.glm_moe_dsa.perf import config

    monkeypatch.setattr(config, "is_ivcore30", lambda: True)
    monkeypatch.delenv("VLLM_ILU_GLM_DSA_PERF", raising=False)
    disabled = glm_model.IluGlmMoeDsaDecoderLayer(vllm_cfg, prefix="model.layers.78")
    assert not disabled.mlp._ixmm_ll_decode_enabled
    monkeypatch.setenv("VLLM_ILU_GLM_DSA_PERF", "1")
    d_partial = glm_model.IluGlmMoeDsaDecoderLayer(vllm_cfg, prefix="model.layers.78")
    assert getattr(d_partial.mlp.experts.routed_experts, ixmm_ll._CAPACITIES_ATTR) == (
        1,
        2,
        4,
    )
    assert d_partial.mlp._ixmm_ll_decode_enabled is True

    # 4) Unbounded MAX_TOKENS=0: target keeps (4, 8), draft gets (1, 2, 4, 8, 16).
    monkeypatch.setenv("VLLM_ILU_GLM_IXMM_LL_MAX_TOKENS", "0")
    t_full = glm_model.IluGlmMoeDsaDecoderLayer(vllm_cfg, prefix="model.layers.5")
    d_full = glm_model.IluGlmMoeDsaDecoderLayer(vllm_cfg, prefix="model.layers.78")
    assert getattr(t_full.mlp.experts.routed_experts, ixmm_ll._CAPACITIES_ATTR) == (
        4,
        8,
    )
    assert getattr(d_full.mlp.experts.routed_experts, ixmm_ll._CAPACITIES_ATTR) == (
        1,
        2,
        4,
        8,
        16,
    )


@pytest.mark.parametrize("group_size", [0, 128])
def test_quantize_w4a8_mse_chunk_shared_per_channel_and_grouped(
    monkeypatch, group_size
):
    import sys

    from vllm_iluvatar.model_executor.layers.quantization.common import (
        dense_w4a8 as dw4,
    )
    from vllm_iluvatar.models.glm_moe_dsa.perf import projections

    rng = torch.Generator(device="cpu").manual_seed(1234 + group_size)
    w = torch.randn((32, 256), generator=rng, dtype=torch.bfloat16)
    chunk = w.float()

    q_actual, s_actual = dw4.quantize_w4a8_mse_chunk(chunk, group_size)

    # Independent reference MSE search
    c, k = chunk.shape
    eff_gs = group_size if group_size > 0 else k
    ng = k // eff_gs
    cg = chunk.view(c, ng, eff_gs)
    amax = cg.abs().amax(dim=2, keepdim=True)
    best_err = torch.full((c, ng), float("inf"))
    best_s = (amax / 7.0).clamp(min=1e-8).squeeze(-1)
    for ratio in dw4._MSE_CLIP_RATIOS:
        s = (amax * ratio / 7.0).clamp(min=1e-8)
        q = torch.round(cg / s).clamp(-8, 7)
        err = ((q * s - cg) ** 2).mean(dim=2)
        better = err < best_err
        best_err = torch.where(better, err, best_err)
        best_s = torch.where(better, s.squeeze(-1), best_s)
    q_ref = (
        torch.round(cg / best_s.unsqueeze(-1)).clamp(-8, 7).to(torch.int8).view(c, k)
    )
    s_ref = best_s if group_size > 0 else best_s.squeeze(-1)

    assert torch.equal(q_actual, q_ref)
    assert torch.equal(s_actual, s_ref)

    # Verify projections._quantize_head delegates to the same helper
    captured_q: list[torch.Tensor] = []

    def _fake_preswizzle(q_kn: torch.Tensor, panel_n: int = 0) -> torch.Tensor:
        captured_q.append(q_kn.clone())
        # Pack dummy [1, K, N//2] matching expected slice shape
        return torch.zeros(
            (1, q_kn.shape[1], q_kn.shape[2] // 2), dtype=torch.int8, device=q_kn.device
        )

    fake_ixmm_mod = SimpleNamespace(preswizzle_w4a8_weight=_fake_preswizzle)
    monkeypatch.setitem(sys.modules, "ixmm.gemm.i4_i8_fp16", fake_ixmm_mod)
    _packed, lm_scale = projections._quantize_head(w, group_size, chunk_rows=32)
    assert len(captured_q) == 1
    assert torch.equal(captured_q[0].squeeze(0).transpose(0, 1), q_actual)
    expected_lm_scale = (
        s_actual.transpose(0, 1).unsqueeze(0).contiguous()
        if group_size > 0
        else s_actual.unsqueeze(0).contiguous()
    )
    assert torch.equal(lm_scale, expected_lm_scale)


@pytest.mark.parametrize("tp,valid", [(1, True), (2, True), (4, False), (8, False)])
def test_w4_vocab_checks_local_n_before_packing(monkeypatch, tp, valid):
    from vllm_iluvatar.models.glm_moe_dsa.perf.projections import supports_w4_head

    w = SimpleNamespace(
        is_cuda=True, ndim=2, dtype=torch.bfloat16, shape=(154880 // tp, 6144)
    )
    assert supports_w4_head(w, 128) is valid
    assert not supports_w4_head(w, 320)
    if not valid:
        from vllm_iluvatar.models.glm_moe_dsa import fp8_mtp
        from vllm_iluvatar.models.glm_moe_dsa.perf import projections

        factory = Mock()
        monkeypatch.setattr(fp8_mtp, "_Fp8DraftLMHeadProxy", factory)
        monkeypatch.setenv("VLLM_ILU_GLM_MTP_W4A8_LM_HEAD_GROUP_SIZE", "128")
        layer = SimpleNamespace(_fp8_head_proxy=None)
        head = SimpleNamespace(weight=w)
        projections.refresh_draft(layer, head, None, True)
        projections.refresh_draft(layer, head, None, True)
        assert layer._fp8_head_proxy is factory.return_value
        factory.assert_called_once_with(head, None)
        factory.return_value.refresh.assert_called_once_with(head)
    w.shape = (128, 128)
    assert not supports_w4_head(w, 128)


@pytest.mark.parametrize("mode", ["w4", "group_mismatch", "pack_failed"])
@torch.inference_mode()
def test_glm_head_reload_replays_selected_precision(
    monkeypatch, default_vllm_config, mode
):
    from vllm_iluvatar.model_executor.layers.quantization.configs.fp8 import (
        IluFp8Config,
    )
    from vllm_iluvatar.models.glm_moe_dsa import fp8_model, fp8_mtp
    from vllm_iluvatar.models.glm_moe_dsa.perf import projections

    if not torch.cuda.is_available() or not fp8_mtp.is_ivcore30():
        pytest.skip("GLM head graphs require ivcore30")
    default_vllm_config.model_config = SimpleNamespace(dtype=torch.bfloat16)
    monkeypatch.setenv("VLLM_ILU_GLM_DSA_PERF", "1")
    monkeypatch.setenv("VLLM_ILU_GLM_TARGET_W8A8_LM_HEAD", "1")
    monkeypatch.setenv("VLLM_ILU_GLM_TARGET_W4A8_LM_HEAD", "0")
    monkeypatch.setenv("VLLM_ILU_GLM_MTP_W4A8_LM_HEAD", "1")
    monkeypatch.setenv("VLLM_ILU_GLM_MTP_FP8_LM_HEAD", "1")
    monkeypatch.setenv(
        "VLLM_ILU_GLM_MTP_W4A8_LM_HEAD_GROUP_SIZE",
        "320" if mode == "group_mismatch" else "128",
    )
    if mode == "pack_failed":
        failed = Mock(side_effect=RuntimeError("packing unavailable"))
        monkeypatch.setattr(projections, "W4A8HeadProxy", failed)

    def make_head():
        h = torch.nn.Linear(6144, 512, bias=False, device="cuda", dtype=torch.bfloat16)
        h.tp_size = 1
        h.shard_indices = None
        return h

    target = fp8_model.IluGlmMoeDsaFp8ForCausalLM.__new__(
        fp8_model.IluGlmMoeDsaFp8ForCausalLM
    )
    draft = fp8_mtp.IluGlmMoeDsaFp8MTP.__new__(fp8_mtp.IluGlmMoeDsaFp8MTP)
    torch.nn.Module.__init__(target)
    torch.nn.Module.__init__(draft)
    target.lm_head = make_head()
    head = make_head()
    source = head.weight
    layer = SimpleNamespace(
        shared_head=SimpleNamespace(head=head), _fp8_head_proxy=None
    )
    draft.model = SimpleNamespace(layers={"78": layer})
    draft.quant_config = IluFp8Config(
        is_checkpoint_fp8_serialized=True, weight_block_size=[128, 128]
    )
    target._ilu_post_weight_reload()
    draft.refresh_fp8_draft_heads()
    a, b = target.active_lm_head, layer._fp8_head_proxy
    assert isinstance(a, projections.W8A8HeadProxy)
    assert isinstance(
        b, projections.W4A8HeadProxy if mode == "w4" else fp8_mtp._Fp8DraftLMHeadProxy
    )

    def addresses():
        return [t.data_ptr() for p in (a, b) for t in (p.weight, p.weight_scale)]

    pointers = addresses()
    x = torch.randn(8, 6144, device="cuda", dtype=torch.bfloat16)

    def run():
        return [p.quant_method.apply(p, x) for p in (a, b)]

    for _ in range(3):
        initial = run()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        out = run()
    # finish_weight_update also refreshes the heads on non-head transfers.
    draft.refresh_fp8_draft_heads()
    target._ilu_post_weight_reload()
    graph.replay()
    assert addresses() == pointers
    assert all(torch.equal(a, b) for a, b in zip(out, initial))
    for i in range(2):
        for h in (head, target.lm_head):
            h.load_state_dict({"weight": -h.weight})
        target._ilu_post_weight_reload()
        draft.refresh_fp8_draft_heads()
        assert head.weight is source and head.weight.numel() == 512 * 6144
        assert target.active_lm_head is a and layer._fp8_head_proxy is b
        assert addresses() == pointers
        graph.replay()
        for actual, eager, original in zip(out, run(), initial):
            assert torch.equal(actual, eager)
            assert torch.equal(actual, original) == (i == 1)
    if mode == "pack_failed":
        failed.assert_called_once()


@pytest.mark.parametrize("panel", [False, True])
@torch.inference_mode()
def test_glm_dense_w4a8_does_not_pack_absorbed_kv(
    monkeypatch, default_vllm_config, panel
):
    from vllm_iluvatar.config import ilu_compute
    from vllm_iluvatar.model_executor.layers.quantization.backends.fp8.linear import (
        IluFp8LinearMethod,
    )
    from vllm_iluvatar.model_executor.layers.quantization.configs.fp8 import (
        IluFp8Config,
    )
    from vllm_iluvatar.models.glm_moe_dsa.fp8_attention import IluGlmMoeDsaFp8SparseMLA
    from vllm_iluvatar.models.glm_moe_dsa.perf import projections

    if not torch.cuda.is_available() or not projections.config.is_ivcore30():
        pytest.skip("W4A8 conversion requires ivcore30")
    default_vllm_config.model_config = SimpleNamespace(dtype=torch.bfloat16)
    monkeypatch.setattr(ilu_compute, "fp8_linear_backend", lambda: "w8a8_int8")
    monkeypatch.setenv("VLLM_ILU_GLM_DSA_PERF", "1")
    monkeypatch.setenv("VLLM_ILU_GLM_DENSE_W4A8_TARGETS", "kv_b_proj,o_proj")
    monkeypatch.setenv("VLLM_ILU_GLM_DENSE_W4A8_PANEL4D", str(int(panel)))
    monkeypatch.setenv("VLLM_ILU_GLM_DENSE_W4A8_GROUP_SIZE", "128")
    monkeypatch.setenv("VLLM_ILU_SUPPRESS_W4A8_QUANT_LOG", "0")
    attn = IluGlmMoeDsaFp8SparseMLA.__new__(IluGlmMoeDsaFp8SparseMLA)
    torch.nn.Module.__init__(attn)
    attn.prefix = "model.layers.0.self_attn"
    attn.o_proj = torch.nn.Module()
    attn.kv_b_proj = torch.nn.Module()
    attn.kv_b_proj.bmm_geom = SimpleNamespace(
        num_heads=8, qk_nope_head_dim=128, v_head_dim=128, kv_lora_rank=512
    )
    for name, layer in attn.named_children():
        layer.prefix = attn.prefix + "." + name
        layer.weight_block_size = [128, 128]
        layer.logical_widths = [2048]
        layer.weight = torch.nn.Parameter(
            torch.ones((2048, 512), device="cuda", dtype=torch.float8_e4m3fn),
            requires_grad=False,
        )
        layer.weight_scale_inv = torch.nn.Parameter(
            torch.ones((16, 4), device="cuda"), requires_grad=False
        )
    projections.configure_dense_w4a8(attn)
    for layer in attn.children():
        config = IluFp8Config(
            is_checkpoint_fp8_serialized=True, weight_block_size=[128, 128]
        )
        method = IluFp8LinearMethod(config)
        method.process_weights_after_loading(layer)
    assert attn.o_proj.weight.ndim == (4 if panel else 3)
    assert attn.kv_b_proj.weight.ndim == 2
    attn._build_bf16_absorb()
    for w in (attn.W_UK, attn.W_UV):
        assert w.shape == (8, 128, 512)
        torch.testing.assert_close(w, torch.ones_like(w))


def test_glm_perf_scoped_envs_are_opt_in(monkeypatch):
    from vllm_iluvatar import envs
    from vllm_iluvatar.models.glm_moe_dsa.perf import config

    config.register_scoped_envs()
    assert all(envs.is_scoped_env(key) for key in config._SCOPED)
    monkeypatch.setattr(config, "is_ivcore30", lambda: True)
    monkeypatch.delenv("VLLM_ILU_GLM_DSA_PERF", raising=False)
    monkeypatch.setenv("VLLM_ILU_GLM_TARGET_W4A8_LM_HEAD", "1")
    assert not config.enabled()
    monkeypatch.setenv("VLLM_ILU_GLM_DSA_PERF", "1")
    assert config.enabled() and config.target_w4()
    monkeypatch.setattr(config, "is_ivcore30", lambda: False)
    assert not config.enabled()
