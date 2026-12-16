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
