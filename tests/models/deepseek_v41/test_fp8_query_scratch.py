# SPDX-License-Identifier: Apache-2.0
from types import SimpleNamespace

import pytest
import torch
from vllm.config import CompilationMode, CUDAGraphMode

from vllm_iluvatar.models.deepseek_v41 import model
from vllm_iluvatar.models.deepseek_v41.attention import _fp8_query_buffers


def _config():
    return SimpleNamespace(
        compilation_config=SimpleNamespace(
            mode=CompilationMode.NONE, cudagraph_mode=CUDAGraphMode.NONE
        ),
        parallel_config=SimpleNamespace(
            data_parallel_size=8,
            pipeline_parallel_size=1,
            tensor_parallel_size=1,
            enable_expert_parallel=True,
            use_ubatching=False,
        ),
        kv_transfer_config=None,
    )


@pytest.fixture
def enabled(monkeypatch):
    monkeypatch.setattr(model.ilu_envs, "VLLM_ILU_V41_SHARE_FP8_QUERY_SCRATCH", True)
    monkeypatch.setattr(model, "is_ivcore30", lambda: True)


def test_scratch_is_owned_by_model_and_shape(enabled):
    cfg = _config()
    a, b = model._model_fp8_query_scratch(cfg), model._model_fp8_query_scratch(cfg)
    assert a is not None and b is not None and a is not b
    shape = (16, 2, 512)
    output = torch.empty(shape)
    first = _fp8_query_buffers(output, a)
    assert _fp8_query_buffers(torch.empty(shape), a) is first
    other_model = _fp8_query_buffers(output, b)
    other_shape = _fp8_query_buffers(torch.empty((16, 4, 512)), a)
    private = _fp8_query_buffers(output, None)
    second_private = _fp8_query_buffers(output, None)
    for i, buf in enumerate(first):
        assert (
            len(
                {
                    group[i].data_ptr()
                    for group in (
                        first,
                        other_model,
                        other_shape,
                        private,
                        second_private,
                    )
                }
            )
            == 5
        )
    q, scale, workspace = first
    assert q.shape == shape and q.dtype == torch.float8_e4m3fn
    assert scale.shape == (16,) and workspace.shape == (256,)
    assert scale.dtype == workspace.dtype == torch.float32


@pytest.mark.parametrize(
    ("attr", "value"),
    [
        ("data_parallel_size", 1),
        ("tensor_parallel_size", 2),
        ("pipeline_parallel_size", 2),
        ("enable_expert_parallel", False),
        ("use_ubatching", True),
    ],
)
def test_reject_other_parallel_execution(enabled, attr, value):
    cfg = _config()
    setattr(cfg.parallel_config, attr, value)
    assert model._model_fp8_query_scratch(cfg) is None


@pytest.mark.parametrize(
    ("connector", "producer", "consumer", "eligible"),
    [
        ("OffloadingConnector", True, False, True),
        ("OffloadingConnector", True, True, False),
        ("OffloadingConnector", False, True, False),
        ("IluNixlPushConnector", True, False, False),
    ],
)
def test_connector_scope(enabled, connector, producer, consumer, eligible):
    cfg = _config()
    cfg.kv_transfer_config = SimpleNamespace(
        kv_connector=connector, is_kv_producer=producer, is_kv_consumer=consumer
    )
    assert (model._model_fp8_query_scratch(cfg) is not None) == eligible


def test_reject_disabled_graph_compilation_and_other_arch(enabled, monkeypatch):
    cfg = _config()
    cfg.compilation_config.cudagraph_mode = CUDAGraphMode.FULL
    assert model._model_fp8_query_scratch(cfg) is None
    cfg.compilation_config.cudagraph_mode = CUDAGraphMode.NONE
    cfg.compilation_config.mode = CompilationMode.VLLM_COMPILE
    assert model._model_fp8_query_scratch(cfg) is None
    cfg.compilation_config.mode = CompilationMode.NONE
    monkeypatch.setattr(model, "is_ivcore30", lambda: False)
    assert model._model_fp8_query_scratch(cfg) is None
    monkeypatch.setattr(model, "is_ivcore30", lambda: True)
    monkeypatch.setattr(model.ilu_envs, "VLLM_ILU_V41_SHARE_FP8_QUERY_SCRATCH", False)
    assert model._model_fp8_query_scratch(cfg) is None


def test_layer_builder_preserves_cq_constructor_and_shares_only_base_layers(
    enabled, monkeypatch
):
    from inspect import signature

    from vllm_iluvatar.models.deepseek_v41.perf.ivcore30.decoder import CQDecoderForward

    cfg = _config()
    pp = SimpleNamespace(world_size=1, rank_in_group=0)
    holder = SimpleNamespace(
        config=SimpleNamespace(num_hidden_layers=2, compress_ratios=(0, 0)),
        topk_indices_buffer=None,
    )
    monkeypatch.setattr(
        model, "get_offloader", lambda: SimpleNamespace(wrap_modules=list)
    )
    signature_cq = signature(CQDecoderForward.__init__)

    def make_cq(*args, **kwargs):
        signature_cq.bind(object(), *args, **kwargs)
        return torch.nn.Identity()

    holder.decoder_layer_cls = make_cq
    model.IluDeepseekV41Model._build_layers(holder, cfg, "model", pp)
    assert len(holder.layers) == 2
    pools = []

    def init_base(layer, *args, fp8_query_scratch, **kwargs):
        torch.nn.Module.__init__(layer)
        pools.append(fp8_query_scratch)

    monkeypatch.setattr(model.IluDeepseekV41DecoderLayer, "__init__", init_base)
    holder.decoder_layer_cls = model.IluDeepseekV41DecoderLayer
    model.IluDeepseekV41Model._build_layers(holder, cfg, "model", pp)
    assert len(pools) == 2 and pools[0] is pools[1] and pools[0] is not None
