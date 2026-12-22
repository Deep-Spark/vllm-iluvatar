# SPDX-License-Identifier: Apache-2.0
"""Shared MiniMax graph contracts."""

from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

from vllm_iluvatar.models.minimax_m3 import model


@pytest.fixture
def config():
    return SimpleNamespace(
        hidden_size=8,
        intermediate_size=16,
        num_local_experts=4,
        num_experts_per_tok=2,
        scoring_func="sigmoid",
        hidden_act="swigluoai",
        swiglu_limit=7.0,
        swiglu_alpha=1.7,
        swiglu_beta=1.0,
    )


def test_router_and_expert_contract(monkeypatch, config):
    quant_config = Mock()
    gate = Mock(return_value=SimpleNamespace(out_dtype=torch.float32))
    experts = Mock()
    monkeypatch.setattr(model, "get_tensor_model_parallel_world_size", lambda: 1)
    monkeypatch.setattr(model, "GateLinear", gate)
    monkeypatch.setattr(model, "FusedMoEFactory", experts)
    model.MiniMaxM3MoE(config, 0, quant_config=quant_config, reduce_results=False)
    assert gate.call_args.kwargs["params_dtype"] == torch.bfloat16
    args = experts.call_args.kwargs
    assert args["activation"] == "swigluoai_uninterleave"
    for name in ("swiglu_limit", "swiglu_alpha", "swiglu_beta"):
        assert args[name] == getattr(config, name)
    assert args["reduce_results"] is False
    assert args["quant_config"] is quant_config


def test_unconverted_mlp(monkeypatch, config):
    monkeypatch.setattr(
        model, "MergedColumnParallelLinear", lambda *a, **kw: lambda x: (x + 1, None)
    )
    monkeypatch.setattr(
        model, "RowParallelLinear", lambda *a, **kw: lambda x: (x * 3, None)
    )
    monkeypatch.setattr(model, "SiluAndMulWithClamp", lambda **kw: lambda x: x.square())
    mlp = model.MiniMaxM3MLP(config, 16)
    x = torch.tensor([1.0, 2.0])
    torch.testing.assert_close(mlp(x), (x + 1).square() * 3)


@pytest.mark.parametrize("pp", [1, 2])
def test_deferred_reductions(pp):
    cls = model.MiniMaxM3DecoderLayer
    layers = []
    for moe in [False, True, False]:
        layer = cls.__new__(cls)
        torch.nn.Module.__init__(layer)
        layer.is_moe_layer = moe
        layer.mlp = SimpleNamespace(down_proj=SimpleNamespace(reduce_results=pp > 1))
        layer.block_sparse_moe = SimpleNamespace(
            experts=SimpleNamespace(
                moe_config=SimpleNamespace(skip_final_all_reduce=pp == 1)
            )
        )
        layers.append(layer)
    stub = SimpleNamespace(start_layer=0, end_layer=3, layers=layers)
    model.MiniMaxM3Model._configure_reductions(stub)
    assert [x.fuse_input_allreduce for x in layers] == [
        False,
        pp == 1,
        pp == 1,
    ]
    assert stub.fuse_final_norm_allreduce == (pp == 1)


def _backbone():
    obj = model.MiniMaxM3Model.__new__(model.MiniMaxM3Model)
    torch.nn.Module.__init__(obj)
    return obj


@pytest.mark.parametrize(
    "cache,rows",
    [
        ("auto", 16),
        ("fp8", None),
        ("fp8_e4m3", None),
    ],
)
def test_shared_topk_buffer(monkeypatch, cache, rows):
    monkeypatch.setattr(model, "get_tensor_model_parallel_world_size", lambda: 8)
    obj = _backbone()
    obj.use_fp8_attention = cache in ("fp8", "fp8_e4m3")
    obj.config = SimpleNamespace(
        sparse_attention_config=dict(
            sparse_topk_blocks=16,
            sparse_init_block=0,
            sparse_local_block=1,
            sparse_block_size=128,
            sparse_num_index_heads=4,
            sparse_index_dim=128,
        )
    )
    cfg = SimpleNamespace(
        scheduler_config=SimpleNamespace(max_num_batched_tokens=9),
        compilation_config=SimpleNamespace(cudagraph_capture_sizes=[1, 13]),
        device_config=SimpleNamespace(device="cpu"),
    )
    buf = obj._make_topk_buffer(cfg)
    assert buf is obj.topk_indices_buffer
    if rows is None:
        assert buf is None
    else:
        assert buf.shape == (rows, 1, 16) and buf.dtype == torch.int32
        assert dict(obj.named_buffers())["topk_indices_buffer"] is buf
        assert "topk_indices_buffer" not in obj.state_dict()


def test_expert_scale_conversion():
    m = _backbone()
    name = "layers.1.block_sparse_moe.experts.0.w1.weight_global_scale"
    weight = torch.tensor(4.0)
    mapped, value = m._prepare_weight(name, weight)
    assert mapped == name.replace("weight_global_scale", "weight_scale_2")
    assert value.item() == 0.25


def test_dense_attention_split_and_projection(monkeypatch):
    from vllm_iluvatar.models.minimax_m3 import attention
    from vllm_iluvatar.models.minimax_m3.attention import MiniMaxM3Attention as cls

    layer = cls.__new__(cls)
    torch.nn.Module.__init__(layer)
    layer.num_heads, layer.num_kv_heads = 2, 1
    layer.q_size, layer.kv_size = 4, 2
    layer.q_norm = layer.k_norm = SimpleNamespace(
        weight=torch.ones(2), variance_epsilon=1e-6
    )
    layer.rotary_emb = SimpleNamespace(cos_sin_cache=torch.ones(1, 2), rotary_dim=2)
    layer.qkv_proj = lambda x: (x.clone(), None)
    layer.o_proj = lambda x: (x * 2, None)
    layer.attn = lambda q, k, v: q + k.repeat(1, 2) - v.repeat(1, 2)

    def insert(qkv, *args):
        qkv[:, :4].add_(1)

    monkeypatch.setattr(
        attention.ixf_ops, "fused_minimax_m3_qknorm_rope_kv_insert", insert
    )
    x = torch.arange(8.0).reshape(1, 8)
    torch.testing.assert_close(
        layer(torch.tensor([0]), x), torch.tensor([[-2.0, 0.0, 2.0, 4.0]])
    )


def test_original_bf16_checkpoint(tmp_path):
    """Stream unquantized HF tensors through the VL, text and backbone loaders."""
    from safetensors.torch import load_file, save_file

    nn = torch.nn
    vl = model.MiniMaxM3SparseForConditionalGeneration.__new__(
        model.MiniMaxM3SparseForConditionalGeneration
    )
    nn.Module.__init__(vl)
    vl.quant_config = None
    cls = vl.text_model_class
    vl._configure_quantization()
    text = cls.__new__(cls)
    nn.Module.__init__(text)
    vl.language_model = text
    text.model = _backbone()
    text.model.config = SimpleNamespace(num_local_experts=2)
    text.model.embed_tokens = nn.Embedding(4, 8, dtype=torch.bfloat16)
    text.model.norm = nn.LayerNorm(8, bias=False, dtype=torch.bfloat16)
    text.lm_head = nn.Linear(8, 4, bias=False, dtype=torch.bfloat16)
    tensors = {k: torch.randn_like(v) for k, v in vl.named_parameters()}

    layer = nn.Module()
    text.model.layers = nn.ModuleList([layer])
    layer.self_attn = nn.Module()
    qkv = nn.Linear(8, 24, bias=False, dtype=torch.bfloat16)
    layer.self_attn.qkv_proj = qkv
    prefix = "language_model.model.layers.0."
    expected = dict(tensors)

    def load_qkv(param, value, shard_id):
        param.data.chunk(3)["qkv".index(shard_id)].copy_(value)

    qkv.weight.weight_loader = load_qkv
    parts = []
    for proj in "qkv":
        part = torch.randn(8, 8, dtype=torch.bfloat16)
        tensors[prefix + f"self_attn.{proj}_proj.weight"] = part
        parts.append(part)
    expected[prefix + "self_attn.qkv_proj.weight"] = torch.cat(parts)

    layer.block_sparse_moe = nn.Module()
    experts = layer.block_sparse_moe.experts = nn.Module()
    routed = experts.routed_experts = nn.Module()
    routed.w13_weight = nn.Parameter(torch.empty(2, 16, 8, dtype=torch.bfloat16))
    routed.w2_weight = nn.Parameter(torch.empty(2, 8, 8, dtype=torch.bfloat16))

    def load_expert(param, value, name, *, expert_id, shard_id):
        target = param.data[expert_id]
        if shard_id != "w2":
            target = target.chunk(2)[("w1", "w3").index(shard_id)]
        target.copy_(value)

    routed.w13_weight.weight_loader = routed.w2_weight.weight_loader = load_expert
    prefix += "block_sparse_moe.experts."
    gate_up, down = [], []
    for expert_id in range(2):
        w1, w2, w3 = torch.randn(3, 8, 8, dtype=torch.bfloat16)
        for i, part in enumerate((w1, w2, w3), 1):
            tensors[prefix + f"{expert_id}.w{i}.weight"] = part
        gate_up.append(torch.cat((w1, w3)))
        down.append(w2)
    expected[prefix + "routed_experts.w13_weight"] = torch.stack(gate_up)
    expected[prefix + "routed_experts.w2_weight"] = torch.stack(down)
    path = tmp_path / "model.safetensors"
    save_file(tensors, path)
    assert vl.load_weights(load_file(path).items()) == set(expected)
    for name, param in vl.named_parameters():
        assert torch.equal(param, expected[name]), name
