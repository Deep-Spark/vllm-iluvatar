# SPDX-License-Identifier: Apache-2.0
"""Shared-expert SwiGLU quantization integration."""

from types import SimpleNamespace
from unittest.mock import Mock

import ixformer.inference.functions as ixf_ops
import pytest
import torch
import torch.nn.functional as F
from conftest import requires_corex30

from vllm_iluvatar.models.glm_moe_dsa import model as model_mod


def make_mlp(
    monkeypatch,
    *,
    enabled=True,
    static=False,
    symmetric=True,
    w8a8=True,
    quant_method=None,
):
    scheme = model_mod.IluW8A8Int8LinearBackend.__new__(
        model_mod.IluW8A8Int8LinearBackend
    )
    scheme.is_static_input_scheme = static
    scheme.input_symmetric = symmetric

    class GateUp(torch.nn.Module):
        def forward(self, x):
            return x, None

    class Down(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.scheme = scheme if w8a8 else None
            self.input_is_parallel = True
            self.quant_method = quant_method

        def forward(self, x):
            # Keep the real MLP's output visible to test the linear input
            # contract; the W8A8 scheme accepts this tuple without re-quantizing.
            return x, None

    monkeypatch.setattr(
        model_mod, "MergedColumnParallelLinear", lambda *a, **k: GateUp()
    )
    monkeypatch.setattr(model_mod, "RowParallelLinear", lambda *a, **k: Down())
    monkeypatch.setattr(model_mod, "SiluAndMul", lambda: torch.nn.Identity())
    return model_mod.IluGlmMoeDsaMLP(
        hidden_size=6144,
        intermediate_size=2048,
        hidden_act="silu",
        fuse_act_quant=enabled,
        fuse_act_quant_fp8=enabled,
    )


@pytest.mark.parametrize("norm_enabled", [False, True])
@pytest.mark.parametrize("act_enabled", [False, True])
def test_ivcore11_dense_mlp_keeps_split_int8(monkeypatch, norm_enabled, act_enabled):
    from vllm_iluvatar.model_executor.kernels.linear.scaled_mm import (
        ilu_fp8_block_scaled_mm as scaled_mm,
    )

    monkeypatch.setattr(scaled_mm, "_is_ivcore30_fn", lambda: False)
    monkeypatch.setattr(model_mod.envs, "VLLM_ILU_FUSE_NORM_QUANT", norm_enabled)
    monkeypatch.setattr(model_mod.envs, "VLLM_ILU_FUSE_ACT_QUANT", act_enabled)
    shared = make_mlp(monkeypatch)
    monkeypatch.setattr(model_mod.IluGlmMoeDsaDecoderLayer, "mla_attention_cls", Mock())
    monkeypatch.setattr(model_mod, "RMSNorm", Mock())
    cfg = Mock(n_routed_experts=None, hidden_act="silu", hidden_size=128)
    config = Mock()
    config.model_config.hf_config = cfg
    dense = model_mod.IluGlmMoeDsaDecoderLayer(config, "model.layers.0").mlp
    x = torch.zeros(2, 128, dtype=torch.bfloat16)
    quant = Mock(return_value=(torch.zeros(2, 64, dtype=torch.int8), torch.ones(2)))
    monkeypatch.setattr(ixf_ops, "silu_and_mul_quant", quant)
    assert dense(x) is x
    quant.assert_not_called()
    if act_enabled:
        assert shared(x)[0] is quant.return_value[0]
        quant.assert_called_once_with(x)
    else:
        assert shared(x) is x
        quant.assert_not_called()


@pytest.mark.parametrize("shared_fp8", [False, True])
@pytest.mark.parametrize("tg300", [False, True])
def test_moe_post_norm_requires_fp8_shared_consumer(monkeypatch, shared_fp8, tg300):
    from vllm_iluvatar.models.glm_moe_dsa import fp8_model

    # Routed FP8 dispatch quantizes its own input, even after weights are bound.
    routed = SimpleNamespace(
        quant_method=SimpleNamespace(supports_prequant_fp8_dispatch=True)
    )
    shared = SimpleNamespace(gate_up_proj=object()) if shared_fp8 else None
    moe = SimpleNamespace(
        experts=SimpleNamespace(routed_experts=routed), shared_experts=shared
    )
    cls = fp8_model.IluGlmMoeDsaFp8DecoderLayer
    attn = SimpleNamespace(fused_qkv_a_proj=object())
    monkeypatch.setattr(cls, "mla_attention_cls", Mock(return_value=attn))
    monkeypatch.setattr(model_mod, "IluGlmMoeDsaMoE", Mock(return_value=moe))
    monkeypatch.setattr(model_mod, "RMSNorm", Mock())
    monkeypatch.setattr(fp8_model, "is_ivcore30", lambda: tg300)
    monkeypatch.setattr(
        fp8_model, "_has_native_fused_add_rms_norm_fp8_quant", lambda: True
    )
    monkeypatch.setattr(fp8_model, "_consumes_int8_tuple", lambda module: False)
    monkeypatch.setattr(fp8_model, "supports_fp8_linear_input", lambda module: True)
    config = Mock()
    config.model_config.hf_config.first_k_dense_replace = 0
    decoder = cls(config, "model.layers.1")
    assert not decoder.fuse_norm_quant_int8
    assert decoder._fuse_input_norm_fp8 is tg300
    assert decoder._fuse_post_norm_fp8 is (tg300 and shared_fp8)
    assert getattr(moe.experts, "fold_packed_shared_residual", False) is (
        tg300 and shared_fp8
    )


@pytest.mark.parametrize(
    "enabled,static,symmetric,w8a8,fused",
    [
        (True, False, True, True, True),
        (False, False, True, True, False),
        (True, True, True, True, False),
        (True, False, False, True, False),
        (True, False, True, False, False),
    ],
)
def test_shared_quant_only_for_dynamic_symmetric_w8a8(
    monkeypatch, enabled, static, symmetric, w8a8, fused
):
    mlp = make_mlp(
        monkeypatch, enabled=enabled, static=static, symmetric=symmetric, w8a8=w8a8
    )
    x = torch.zeros(2, 4096, dtype=torch.bfloat16)
    q, scales = torch.zeros(2, 2048, dtype=torch.int8), torch.ones(2)
    quant = Mock(return_value=(q, scales))
    monkeypatch.setattr(ixf_ops, "silu_and_mul_quant", quant)
    result = mlp(x)
    if fused:
        quant.assert_called_once_with(x)
        assert result[0] is q and result[1] is scales
        assert result[2] == torch.bfloat16
    else:
        quant.assert_not_called()
        assert result is x


@pytest.mark.parametrize("tokens", [8, 32])
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
@torch.inference_mode()
def test_shared_quant_numerics_and_graph(monkeypatch, cuda_device, tokens, dtype):
    mlp = make_mlp(monkeypatch)
    x = torch.zeros(tokens, 4096, device=cuda_device, dtype=dtype)
    mlp(x)  # Warm up native dispatch before capture.
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        q, scales, out_dtype = mlp(x)
    assert out_dtype == dtype
    for seed in [31, 67]:
        gen = torch.Generator().manual_seed(seed)
        x_cpu = (torch.randn(tokens, 4096, generator=gen) * 3).to(dtype)
        x_cpu[0].zero_()
        x.copy_(x_cpu)
        graph.replay()
        gate, up = x_cpu.float().chunk(2, -1)
        product = F.silu(gate) * up
        amax = product.abs().amax(-1)
        inv = torch.where(amax > 0, 127 / amax, 0)
        expected = (product * inv[:, None]).round().clamp(-127, 127).to(torch.int8)
        assert (q.cpu().int() - expected.int()).abs().max() <= 1
        torch.testing.assert_close(scales.cpu(), amax / 127, rtol=2e-5, atol=1e-7)
        eager_q, eager_s, _ = mlp(x)
        assert torch.equal(eager_q, q)
        assert torch.equal(eager_s, scales)


@pytest.mark.parametrize("tokens", [1, 4, 16, 17, 64])
@pytest.mark.parametrize("with_residual", [False, True])
@torch.inference_mode()
def test_fp8_norm_handoff_and_residual(
    cuda_device, default_vllm_config, tokens, with_residual
):
    from vllm_iluvatar.model_executor.kernels.linear.scaled_mm.ilu_fp8_block_scaled_mm import (
        _lookup_activation_prequant,
    )
    from vllm_iluvatar.models.glm_moe_dsa.fp8_model import IluGlmMoeDsaFp8DecoderLayer

    x = torch.randn(tokens, 512, device=cuda_device, dtype=torch.bfloat16)
    residual = torch.randn_like(x) if with_residual else None
    expected = (
        x.clone() if residual is None else (x.float() + residual.float()).bfloat16()
    )
    norm = model_mod.RMSNorm(x.shape[-1], eps=1e-6).to(
        device=cuda_device, dtype=x.dtype
    )

    def consumer(normed):
        entry = _lookup_activation_prequant(normed)
        assert entry is not None
        q, scales = entry
        torch.testing.assert_close(
            q.float() * scales.reshape(-1, 1),
            normed.float(),
            rtol=0.065,
            atol=0.001,
        )
        return normed

    output, updated = IluGlmMoeDsaFp8DecoderLayer._norm_forward(
        norm, consumer, x, residual, True
    )
    assert _lookup_activation_prequant(output) is None
    assert torch.equal(updated, expected)
    reference = F.rms_norm(expected.float(), (512,), norm.weight.float(), eps=1e-6)
    torch.testing.assert_close(output.float(), reference, rtol=0.01, atol=0.001)


def test_fp8_norm_removes_prequant_on_consumer_failure(monkeypatch):
    from vllm_iluvatar.model_executor.kernels.linear.scaled_mm.ilu_fp8_block_scaled_mm import (
        _lookup_activation_prequant,
    )
    from vllm_iluvatar.models.glm_moe_dsa.fp8_model import IluGlmMoeDsaFp8DecoderLayer

    x = torch.ones(32, 128, dtype=torch.bfloat16)
    norm = Mock(weight=torch.ones(128), variance_epsilon=1e-6)
    quant = Mock(return_value=(x, None, x.to(torch.float8_e4m3fn), torch.ones(32)))
    monkeypatch.setattr(ixf_ops, "fused_add_rms_norm_fp8_quant", quant)

    def fail(normed):
        assert _lookup_activation_prequant(normed) is not None
        raise RuntimeError("consumer failed")

    with pytest.raises(RuntimeError, match="consumer failed"):
        IluGlmMoeDsaFp8DecoderLayer._norm_forward(norm, fail, x, None, True)
    assert _lookup_activation_prequant(x) is None


@requires_corex30
@pytest.mark.parametrize("norm_enabled", [False, True])
@pytest.mark.parametrize("act_enabled", [False, True])
@pytest.mark.parametrize("tokens", [1, 4, 16, 17, 64])
@torch.inference_mode()
def test_fp8_swiglu_down_projection_reuses_quant(
    monkeypatch, cuda_device, tokens, norm_enabled, act_enabled
):
    from vllm_iluvatar.model_executor.kernels.linear.scaled_mm.ilu_fp8_block_scaled_mm import (
        Fp8LinearInput,
        IluFp8BlockScaledMMKernel,
    )

    monkeypatch.setattr(model_mod.envs, "VLLM_ILU_FUSE_NORM_QUANT", norm_enabled)
    monkeypatch.setattr(model_mod.envs, "VLLM_ILU_FUSE_ACT_QUANT", act_enabled)
    monkeypatch.setattr(model_mod.envs, "VLLM_ILU_FP8_BLOCK_SCALED_NATIVE", False)
    method = SimpleNamespace(
        fp8_linear=object.__new__(IluFp8BlockScaledMMKernel),
        block_quant=True,
        int8_scheme=None,
    )
    mlp = make_mlp(monkeypatch, w8a8=False, quant_method=method)
    assert mlp.fuse_act_quant_fp8 is act_enabled
    x = torch.randn(tokens, 1024, device=cuda_device, dtype=torch.bfloat16)
    gate, up = x.float().chunk(2, -1)
    expected = F.silu(gate) * up
    mlp.act_fn.forward = lambda _: expected.bfloat16()

    def down(pair):
        if not act_enabled:
            assert isinstance(pair, torch.Tensor) and pair.dtype == torch.bfloat16
            return pair.float(), None
        assert isinstance(pair, Fp8LinearInput)
        q, scale = pair
        return q.float() * scale.reshape(-1, 1), None

    mlp.down_proj.forward = Mock(side_effect=down)
    result = mlp(x)
    torch.testing.assert_close(result, expected, rtol=0.075, atol=0.001)
    mlp.down_proj.forward.assert_called_once()


@pytest.mark.parametrize(
    "heads,tokens,fuse_single",
    [
        (64, 1, False),
        (64, 2, True),
        (32, 3, True),
        (32, 4, False),
        (32, 8, False),
        (32, 16, False),
        (32, 17, True),
    ],
)
@requires_corex30
def test_fp8_q_projection_tracks_active_indexer(
    monkeypatch, cuda_device, heads, tokens, fuse_single
):
    from vllm_iluvatar.models.glm_moe_dsa import attention as attn_mod

    monkeypatch.setattr(attn_mod.envs, "VLLM_ILU_FUSE_NORM_QUANT", True)
    monkeypatch.setattr(attn_mod, "selected_native_backend", lambda op: True)
    monkeypatch.setattr(attn_mod, "supports_fp8_linear_input", lambda layer: True)
    x = torch.zeros(tokens, 2048, device=cuda_device, dtype=torch.bfloat16)
    attn = SimpleNamespace(
        indexer=SimpleNamespace(wq_b=object()),
        q_b_proj=object(),
        num_local_heads=heads,
        qk_head_dim=256,
        skip_topk=True,
    )
    can_fuse = attn_mod._can_fuse_q_a_norm_fp8_quant
    assert can_fuse(attn, x) is fuse_single
    attn.skip_topk = False
    assert can_fuse(attn, x)
    attn.indexer = None
    assert can_fuse(attn, x) is fuse_single


@pytest.mark.parametrize("tokens", [1, 4, 16, 17, 64])
@pytest.mark.parametrize(
    "fallback", [None, "q_b", "indexer", "reference", "misaligned", "norm_off"]
)
@torch.inference_mode()
def test_fp8_q_a_norm_reuses_quant_for_q_b_and_indexer(
    monkeypatch, cuda_device, tokens, fallback
):
    from vllm_iluvatar.model_executor.kernels.linear.scaled_mm.ilu_fp8_block_scaled_mm import (  # noqa: E501
        Fp8LinearInput,
        IluFp8BlockScaledMMKernel,
    )
    from vllm_iluvatar.models.glm_moe_dsa import attention as attn_mod

    monkeypatch.setattr(
        attn_mod.envs, "VLLM_ILU_FUSE_NORM_QUANT", fallback != "norm_off"
    )

    fp8_method = Mock(
        fp8_linear=object.__new__(IluFp8BlockScaledMMKernel),
        block_quant=True,
        int8_scheme=None,
    )
    qkv = torch.randn(tokens, 2624, device=cuda_device, dtype=torch.bfloat16)
    if fallback == "misaligned":
        qkv = torch.randn(tokens, 2632, device=cuda_device, dtype=torch.bfloat16)[
            :, 1:2625
        ]
    elif fallback == "reference":
        monkeypatch.setattr(attn_mod, "selected_native_backend", lambda name: False)
    q_c_ref = qkv[:, :2048]
    weight = torch.randn(2048, device=cuda_device, dtype=torch.bfloat16) * 0.1 + 1.0
    if fallback is None:
        # Random signed powers of two keep FP8 codes away from midpoints.
        # Row-dependent RMS still exercises the installed rounding contract.
        vals = torch.tensor(
            [0, 1, -1, 2, -2, 4, -4], device=cuda_device, dtype=qkv.dtype
        )
        q_c_ref.copy_(vals[torch.randint(len(vals), q_c_ref.shape, device=cuda_device)])
        q_c_ref[:, 0] = 4
        weight = torch.tensor(
            [1, 0.5, -0.25, 0], device=cuda_device, dtype=qkv.dtype
        ).repeat(512)
    eps = 1e-6

    seen_entries = []

    def fake_q_b(x):
        seen_entries.append(x)
        return (torch.zeros(tokens, 4 * 192, device=cuda_device, dtype=torch.bfloat16),)

    def fake_indexer(hidden, qr, positions, rotary):
        seen_entries.append(qr)

    norm_called = []

    def fake_norm(x):
        norm_called.append(True)
        return ixf_ops.rms_norm(x, weight, eps)

    attn = object.__new__(attn_mod.IluGlmMoeDsaMLAAttention)
    attn.q_lora_rank = 2048
    attn.kv_lora_rank = 512
    attn.qk_rope_head_dim = 64
    attn.num_local_heads = 4
    attn.qk_head_dim = 192
    attn.skip_topk = False
    attn.topk_convert_cache = None
    attn.rotary_emb = Mock()
    attn.fused_qkv_a_proj = Mock(side_effect=lambda _: (qkv,), output_padding_size=0)
    attn.q_a_layernorm = Mock(
        side_effect=fake_norm, weight=weight, variance_epsilon=eps
    )
    attn.q_b_proj = Mock(side_effect=fake_q_b, quant_method=fp8_method, scheme=None)
    attn.indexer = Mock(
        side_effect=fake_indexer,
        wq_b=Mock(quant_method=fp8_method, scheme=None),
    )
    attn.kv_a_layernorm = Mock(
        side_effect=lambda x: x,
        weight=torch.ones(512, device=cuda_device, dtype=torch.bfloat16),
        variance_epsilon=eps,
    )
    attn.mla_attn = Mock(
        use_rms_rope_fp8_kv_fusion=False,
        _decode_prepare_enabled=False,
        side_effect=lambda *a, **kw: torch.zeros(
            tokens, 16, device=cuda_device, dtype=torch.bfloat16
        ),
    )
    attn.o_proj = Mock(
        side_effect=lambda x: (x,), input_is_parallel=True, quant_method=fp8_method
    )

    hidden = torch.randn(tokens, 16, device=cuda_device, dtype=torch.bfloat16)
    positions = torch.arange(tokens, device=cuda_device, dtype=torch.int32)
    if fallback == "indexer":
        attn.indexer.wq_b.quant_method = None
    elif fallback == "q_b":
        attn.q_b_proj.quant_method = None
    attn.topk_convert_cache = Mock()
    attn.forward(positions, hidden)

    assert attn.mla_attn.call_args.kwargs["return_fp8_output"] is (
        attn_mod.supports_fp8_linear_input(attn.o_proj)
    )
    attn.q_b_proj.assert_called_once()
    attn.indexer.assert_called_once()
    attn.topk_convert_cache.invalidate.assert_called_once()
    q_b_entry, idx_entry = seen_entries
    assert q_b_entry is idx_entry
    if fallback is not None or not attn_mod.selected_native_backend(
        attn_mod.FP8_QUANT_OP
    ):
        assert norm_called == [True]
        torch.testing.assert_close(q_b_entry, ixf_ops.rms_norm(q_c_ref, weight, eps))
        return
    assert norm_called == []
    assert isinstance(q_b_entry, Fp8LinearInput)
    # The fused reference follows the installed RMS rounding contract. A split
    # BF16 norm would round once more before quantization on newer ixformer.
    ref_q, ref_s = ixf_ops.fp8_per_token_dynamic_scaled(
        q_c_ref, rms_weight=weight, rms_eps=eps, backend="torch"
    )
    torch.testing.assert_close(
        q_b_entry.values.float(),
        ref_q.float(),
        rtol=0.0,
        atol=0.0,
    )
    torch.testing.assert_close(q_b_entry.scales, ref_s, rtol=2e-6, atol=0)
    split_q, _ = ixf_ops.fp8_per_token_dynamic_scaled(
        ixf_ops.rms_norm(q_c_ref, weight, eps)
    )
    torch.testing.assert_close(
        q_b_entry.values.float(), split_q.float(), rtol=0, atol=0
    )
    # Scaling by the row maximum cancels the common RMS factor. Check all
    # output codes independently of both implementations of the fused op.
    expected = q_c_ref.float() * weight.float() * (448.0 / 4)
    torch.testing.assert_close(q_b_entry.values.float(), expected, rtol=0, atol=0)


@pytest.mark.parametrize(
    "tokens,expect_fused", [(1, True), (4, True), (16, True), (17, False)]
)
@torch.inference_mode()
def test_fp8_absorb_decode_uses_fused_bf16_einsum(
    monkeypatch, cuda_device, tokens, expect_fused
):
    """D2-D: decode absorbed K_up/V_up use fused BF16->FP8 einsum for T<=16."""
    from vllm_iluvatar.models.glm_moe_dsa import fp8_attention as fp8_attn_mod

    if not hasattr(ixf_ops, "fp8_bf16_per_channel_einsum"):
        pytest.skip("fp8_bf16_per_channel_einsum not available")

    G, nope, lora, v_dim = 32, 192, 512, 256
    attn = object.__new__(fp8_attn_mod.IluGlmMoeDsaFp8SparseMLA)
    attn.use_fp8_absorb_up = True
    attn.W_UK = (
        torch.randn((G, lora, nope), dtype=torch.float32, device=cuda_device) * 0.5
    ).to(torch.float8_e4m3fn)
    attn.W_UK_S = torch.ones((G, lora), dtype=torch.float32, device=cuda_device) * 0.01
    attn.W_UV = (
        torch.randn((G, v_dim, lora), dtype=torch.float32, device=cuda_device) * 0.5
    ).to(torch.float8_e4m3fn)
    attn.W_UV_S = torch.ones((G, v_dim), dtype=torch.float32, device=cuda_device) * 0.01
    attn.prefix = "test.attn"

    fused_calls = []
    orig_fused = ixf_ops.fp8_bf16_per_channel_einsum

    def spy_fused(*args, **kwargs):
        fused_calls.append(args[0].shape)
        return orig_fused(*args, **kwargs)

    monkeypatch.setattr(ixf_ops, "fp8_bf16_per_channel_einsum", spy_fused)

    q_full = (
        torch.randn(tokens, G, nope + 64, dtype=torch.bfloat16, device=cuda_device)
        * 0.5
    )
    q_nope = q_full[:, :, :nope]
    out_k = attn._k_up_proj(q_nope)
    assert out_k.shape == (tokens, G, lora)

    attn_o = (
        torch.randn(tokens, G, lora, dtype=torch.bfloat16, device=cuda_device) * 0.5
    )
    out_v = torch.empty((tokens, G, v_dim), dtype=torch.bfloat16, device=cuda_device)
    attn._v_up_proj(attn_o, outputs=out_v)
    assert out_v.shape == (tokens, G, v_dim)

    if expect_fused and fp8_attn_mod.is_ivcore30():
        assert len(fused_calls) == 2
        q_k, s_k = ixf_ops.fp8_grouped_per_token_quant(q_nope, G)
        ref_k = ixf_ops.fp8_per_channel_einsum(q_k, attn.W_UK, s_k, attn.W_UK_S)
        torch.testing.assert_close(out_k.float(), ref_k.float(), rtol=2e-2, atol=2e-2)
        q_v, s_v = ixf_ops.fp8_grouped_per_token_quant(attn_o, G)
        ref_v = ixf_ops.fp8_per_channel_einsum(q_v, attn.W_UV, s_v, attn.W_UV_S)
        torch.testing.assert_close(out_v.float(), ref_v.float(), rtol=2e-2, atol=2e-2)
    else:
        assert len(fused_calls) == 0


@pytest.mark.parametrize("bias", [False, True])
def test_fp8_linear_input_direct_projection(monkeypatch, bias):
    from vllm_iluvatar.model_executor.kernels.linear.scaled_mm.ilu_fp8_block_scaled_mm import (
        Fp8LinearInput,
        IluFp8BlockScaledMMKernel,
    )

    kernel = object.__new__(IluFp8BlockScaledMMKernel)
    kernel.config = Mock(out_dtype=torch.bfloat16)
    weight = torch.ones(16, 128).to(torch.float8_e4m3fn)
    ws = torch.ones(16)
    params = Mock(weight=weight, block_scale=ws)
    monkeypatch.setattr(kernel, "_get_layer_params", Mock(return_value=params))
    x = torch.ones(3, 128).to(torch.float8_e4m3fn)
    scale = torch.tensor([1.0, 2.0, 3.0])
    mm = Mock(return_value=torch.ones(3, 16, dtype=torch.bfloat16))
    monkeypatch.setattr(ixf_ops, "fp8_per_channel_mm", mm)
    b = torch.ones(16, dtype=torch.bfloat16) if bias else None
    out = kernel.apply_weights(Mock(), Fp8LinearInput(x, scale), b)
    mm.assert_called_once_with(x, weight, scale, ws)
    torch.testing.assert_close(out, torch.full_like(out, 2 if bias else 1))
    with pytest.raises(ValueError, match="FP8"):
        kernel.apply_weights(Mock(), Fp8LinearInput(x, scale[:1]))
    mm.assert_called_once()


@pytest.mark.parametrize("rank", [0, 1])
@pytest.mark.parametrize(
    "reason",
    [None, "int8", "no_block", "unsupported", "disabled", "ivcore11", "block_scaled"],
)
def test_fp8_mlp_reduces_once(monkeypatch, rank, reason):
    from vllm.model_executor.layers import linear

    from vllm_iluvatar.model_executor.kernels.linear.scaled_mm import (
        ilu_fp8_block_scaled_mm as scaled_mm,
    )
    from vllm_iluvatar.model_executor.kernels.linear.scaled_mm.ilu_fp8_block_scaled_mm import (
        Fp8LinearInput,
        IluFp8BlockScaledMMKernel,
    )

    monkeypatch.setattr(scaled_mm, "_is_ivcore30_fn", lambda: reason != "ivcore11")
    monkeypatch.setattr(
        scaled_mm.ilu_envs, "VLLM_ILU_FP8_BLOCK_SCALED_NATIVE", reason == "block_scaled"
    )
    method = Mock(
        fp8_linear=(
            None
            if reason == "unsupported"
            else object.__new__(IluFp8BlockScaledMMKernel)
        ),
        int8_scheme=object() if reason == "int8" else None,
        block_quant=reason != "no_block",
    )
    mlp = make_mlp(
        monkeypatch, enabled=reason != "disabled", w8a8=False, quant_method=method
    )
    down = mlp.down_proj
    down.tp_rank, down.tp_size = rank, 2
    down.bias, down.skip_bias_add = None, False
    down.reduce_results = down.return_bias = True
    # Run vLLM's TP control flow and count collectives on each simulated rank.
    down.forward = linear.RowParallelLinear.forward.__get__(down)
    gate_up = torch.randn(4, 128, dtype=torch.bfloat16)
    ref = F.silu(gate_up[:, :64]) * gate_up[:, 64:]
    mlp.act_fn.forward = Mock(return_value=ref)
    pair = (ref.to(torch.float8_e4m3fn), torch.ones(4))
    quant = Mock(return_value=pair)
    monkeypatch.setattr(ixf_ops, "activation_dynamic_scaled_fp8", quant)
    method.apply.return_value = ref
    reduce = Mock(return_value=ref)
    monkeypatch.setattr(linear, "tensor_model_parallel_all_reduce", reduce)
    assert mlp(gate_up) is ref
    reduce.assert_called_once_with(ref)
    method.apply.assert_called_once()
    arg = method.apply.call_args.args[1]
    if reason is None:
        quant.assert_called_once_with(gate_up, act_type="swiglu")
        mlp.act_fn.forward.assert_not_called()
        assert isinstance(arg, Fp8LinearInput)
        assert arg.values is pair[0] and arg.scales is pair[1]
    else:
        quant.assert_not_called()
        mlp.act_fn.forward.assert_called_once_with(gate_up)
        assert arg is ref


@pytest.mark.parametrize("native_avail", [True, False])
def test_fp8_decoder_norm_fusion_requires_native_kernel(monkeypatch, native_avail):
    from ixformer.inference.backend_registry import registry

    from vllm_iluvatar.models.glm_moe_dsa import fp8_model as fp8_model_mod

    monkeypatch.setattr(registry, "resolve", lambda op: "ixformer_native")
    avail = ["torch", "ixformer_native"] if native_avail else ["torch"]
    monkeypatch.setattr(
        registry,
        "available_backends",
        lambda op: avail if op == "fused_add_rms_norm_fp8_quant" else [],
    )
    assert fp8_model_mod._has_native_fused_add_rms_norm_fp8_quant() is native_avail


@pytest.mark.parametrize(
    "reason",
    [None, "no_uv_scale", "bad_v_dim", "large_t", "no_op", "no_native", "reference"],
)
def test_fp8_mla_uv_quant_o_proj_fusion(monkeypatch, reason):
    """Verify IluGlmMoeDsaFp8SparseMLA._v_up_proj_fp8 guards and Fp8LinearInput output."""
    from ixformer.inference.backend_registry import registry

    from vllm_iluvatar.model_executor.kernels.linear.scaled_mm.ilu_fp8_block_scaled_mm import (
        Fp8LinearInput,
    )
    from vllm_iluvatar.models.glm_moe_dsa import fp8_attention
    from vllm_iluvatar.models.glm_moe_dsa.fp8_attention import IluGlmMoeDsaFp8SparseMLA

    monkeypatch.setattr(registry, "reference_backend", lambda op: "torch")
    monkeypatch.setattr(registry, "has_backend_override", lambda op: False)
    monkeypatch.setattr(
        registry,
        "resolve",
        lambda op: "torch" if reason == "reference" else "ixformer_native",
    )
    monkeypatch.setattr(
        registry,
        "available_backends",
        lambda name: ["torch"] if reason == "no_native" else ["ixformer_native"],
    )
    monkeypatch.setattr(
        fp8_attention,
        "_native_einsum_available",
        fp8_attention._native_einsum_available.__wrapped__,
    )

    mla = object.__new__(IluGlmMoeDsaFp8SparseMLA)
    mla.W_UV = torch.zeros(
        64, 128 if reason == "bad_v_dim" else 256, 512, dtype=torch.float8_e4m3fn
    )
    mla.W_UV_S = (
        None if reason == "no_uv_scale" else torch.ones(64, 256, dtype=torch.float32)
    )

    t = 20 if reason == "large_t" else 4
    x = torch.randn(t, 64, 512, dtype=torch.bfloat16)
    fake_q = torch.zeros(t, 64 * 256, dtype=torch.float8_e4m3fn)
    fake_s = torch.ones(t, dtype=torch.float32)
    mock_fn = Mock(return_value=(fake_q, fake_s))
    if reason == "no_op":
        monkeypatch.delattr(ixf_ops, "fp8_bf16_per_channel_einsum_quant", raising=False)
    else:
        monkeypatch.setattr(
            ixf_ops, "fp8_bf16_per_channel_einsum_quant", mock_fn, raising=False
        )

    monkeypatch.setattr(
        IluGlmMoeDsaFp8SparseMLA,
        "_can_use_fused_bf16_fp8_einsum",
        staticmethod(
            lambda inp, expected_r: 1 <= inp.shape[0] <= 16
            and inp.shape[2] == expected_r
        ),
    )
    res = mla._v_up_proj_fp8(x)
    if reason is None:
        mock_fn.assert_called_once_with(x, mla.W_UV, mla.W_UV_S)
        assert isinstance(res, Fp8LinearInput)
        assert res.values is fake_q and res.scales is fake_s
    else:
        mock_fn.assert_not_called()
        assert res is None


@requires_corex30
@pytest.mark.parametrize("tokens", [1, 16])
@torch.inference_mode()
def test_fp8_uv_quant_matches_reference(monkeypatch, cuda_device, tokens):
    """Check the actual V-up to O-projection handoff and layout guards."""
    from vllm_iluvatar.models.glm_moe_dsa import fp8_attention

    mla = object.__new__(fp8_attention.IluGlmMoeDsaFp8SparseMLA)
    groups = 8
    channels = torch.arange(256, device=cuda_device, dtype=torch.float32)
    mla.W_UV = (
        (channels % 9 - 4)
        .view(1, -1, 1)
        .expand(groups, 256, 512)
        .to(torch.float8_e4m3fn)
        .contiguous()
    )
    mla.W_UV_S = ixf_ops.alloc_readsafe_scale(groups, 256, device=cuda_device)
    mla.W_UV_S.copy_(torch.arange(1, groups + 1, device=cuda_device)[:, None] / 32)
    x = torch.zeros((tokens, groups, 520), device=cuda_device, dtype=torch.bfloat16)
    x[:, :, 0] = torch.arange(1, tokens + 1, device=cuda_device)[:, None]
    aligned = x[:, :, :512]
    packed = mla._v_up_proj_fp8(aligned)
    assert packed is not None
    ref, scales = ixf_ops.fp8_bf16_per_channel_einsum_quant(
        aligned, mla.W_UV, mla.W_UV_S, backend="torch"
    )
    torch.testing.assert_close(packed.scales, scales)
    torch.testing.assert_close(packed.values.float(), ref.float())
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        replay = mla._v_up_proj_fp8(aligned)
    aligned.mul_(-2)
    graph.replay()
    torch.testing.assert_close(replay.values.float(), -ref.float())
    torch.testing.assert_close(replay.scales, scales * 2)
    assert mla._v_up_proj_fp8(x[:, :, 1:513]) is None
    monkeypatch.setattr(fp8_attention, "is_ivcore30", lambda: False)
    assert mla._v_up_proj_fp8(aligned) is None
