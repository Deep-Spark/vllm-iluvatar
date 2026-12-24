# SPDX-License-Identifier: Apache-2.0
"""Behavioral tests ensuring GLM INT8 norm+quant fusion hits the exported ixformer op."""

from __future__ import annotations

from types import SimpleNamespace

import ixformer.inference.functions as ixf_ops
import torch

import vllm_iluvatar.models.glm_moe_dsa.attention as glm_attn
import vllm_iluvatar.models.glm_moe_dsa.model as glm_model


def test_glm_decoder_layer_hits_and_consumes_exported_residual_rmsnorm_with_quant(
    monkeypatch,
):
    """Both decoder-layer norm+quant call sites must hit the exported ixformer op."""
    calls: list[dict] = []
    q_in = torch.zeros((2, 4), dtype=torch.int8)
    normed_in = torch.ones((2, 4), dtype=torch.bfloat16)
    res_mid = torch.full((2, 4), 2.0, dtype=torch.bfloat16)
    scale_in = torch.ones((2, 1), dtype=torch.float32)

    q_post = torch.ones((2, 4), dtype=torch.int8)
    res_final = torch.full((2, 4), 3.0, dtype=torch.bfloat16)
    scale_post = torch.full((2, 1), 2.0, dtype=torch.float32)

    outputs = [
        (q_in, normed_in, res_mid, scale_in),
        (q_post, None, res_final, scale_post),
    ]

    def spy_residual_rmsnorm_with_quant(
        hidden_states, weight, *, residual=None, eps=1e-6, return_normed=False
    ):
        calls.append(
            {
                "hidden_states": hidden_states,
                "weight": weight,
                "residual": residual,
                "eps": eps,
                "return_normed": return_normed,
            }
        )
        return outputs[len(calls) - 1]

    # raising=True also verifies ixformer exports `residual_rmsnorm_with_quant`.
    monkeypatch.setattr(
        ixf_ops,
        "residual_rmsnorm_with_quant",
        spy_residual_rmsnorm_with_quant,
        raising=True,
    )
    monkeypatch.setattr(glm_model.envs, "VLLM_ILU_FUSE_NORM_QUANT", True, raising=False)
    monkeypatch.setattr(glm_model, "_FUSE_NORM_QUANT_WARNED", False)

    attn_inputs: list[object] = []
    mlp_inputs: list[object] = []
    attn_out = torch.full((2, 4), 4.0, dtype=torch.bfloat16)
    mlp_out = torch.full((2, 4), 5.0, dtype=torch.bfloat16)

    layer = object.__new__(glm_model.IluGlmMoeDsaDecoderLayer)
    layer.fuse_norm_quant = True
    layer.is_moe_layer = False
    # Non-callable layernorms ensure silent fallback to split RMSNorm fails loudly.
    layer.input_layernorm = SimpleNamespace(
        weight=torch.ones(4, dtype=torch.bfloat16), variance_epsilon=1e-6
    )
    layer.post_attention_layernorm = SimpleNamespace(
        weight=torch.ones(4, dtype=torch.bfloat16), variance_epsilon=1e-5
    )
    layer.self_attn = lambda _pos, x: (attn_inputs.append(x), attn_out)[1]
    layer.mlp = lambda x: (mlp_inputs.append(x), mlp_out)[1]

    positions = torch.tensor([0, 1], dtype=torch.long)
    hidden = torch.zeros((2, 4), dtype=torch.bfloat16)
    residual = torch.ones((2, 4), dtype=torch.bfloat16)

    out, out_residual = layer.forward(positions, hidden, residual)

    assert len(calls) == 2
    assert calls[0]["return_normed"] is True
    assert calls[1]["return_normed"] is False
    assert glm_model._FUSE_NORM_QUANT_WARNED is False
    assert attn_inputs == [(q_in, scale_in, normed_in)]
    assert mlp_inputs == [(q_post, scale_post, res_mid.dtype)]
    assert out is mlp_out
    assert out_residual is res_final


def test_glm_attention_q_a_norm_quant_hits_and_consumes_exported_op(monkeypatch):
    """GLM attention q_a norm+quant must hit the exported op and feed q_b_proj."""
    calls: list[dict] = []
    q_int8 = torch.ones((2, 4), dtype=torch.int8)
    q_scales = torch.full((2, 1), 0.5, dtype=torch.float32)

    def spy_residual_rmsnorm_with_quant(q_c, weight, *, eps=1e-6):
        calls.append({"q_c": q_c, "weight": weight, "eps": eps})
        return q_int8, None, None, q_scales

    # raising=True verifies attention.py's ixf_ops exports `residual_rmsnorm_with_quant`.
    monkeypatch.setattr(
        glm_attn.ixf_ops,
        "residual_rmsnorm_with_quant",
        spy_residual_rmsnorm_with_quant,
        raising=True,
    )
    monkeypatch.setattr(glm_attn.envs, "VLLM_ILU_FUSE_NORM_QUANT", True, raising=False)
    monkeypatch.setattr(glm_attn, "_Q_A_NORM_QUANT_FAILED", False)

    q_b_inputs: list[object] = []
    q_b_out = torch.zeros((2, 4), dtype=torch.bfloat16)
    final_out = torch.full((2, 4), 7.0, dtype=torch.bfloat16)

    class _RecordingQBProj:
        scheme = object.__new__(glm_attn.IluW8A8Int8LinearBackend)

        def __call__(self, x):
            q_b_inputs.append(x)
            return q_b_out, None

    class _DummyMlaAttn:
        use_rms_rope_fp8_kv_fusion = False
        _decode_prepare_enabled = False

        def __call__(self, q, kv_c_normed, k_pe, positions, *, return_fp8_output=False):
            assert return_fp8_output is False
            return q.reshape(-1, 4)

    attn = object.__new__(glm_attn.IluGlmMoeDsaMLAAttention)
    attn.q_lora_rank = 4
    attn.kv_lora_rank = 4
    attn.qk_rope_head_dim = 2
    attn.num_local_heads = 1
    attn.qk_head_dim = 4
    attn.indexer = None
    # Non-callable q_a_layernorm ensures silent fallback to split RMSNorm fails loudly.
    attn.q_a_layernorm = SimpleNamespace(
        weight=torch.ones(4, dtype=torch.bfloat16), variance_epsilon=1e-6
    )
    attn.fused_qkv_a_proj = lambda _x: (
        torch.ones((2, 10), dtype=torch.bfloat16),
        None,
    )
    attn.q_b_proj = _RecordingQBProj()
    attn.kv_a_layernorm = lambda x: x
    attn.mla_attn = _DummyMlaAttn()
    attn.o_proj = lambda _x: (final_out, None)

    positions = torch.tensor([0, 1], dtype=torch.long)
    hidden = torch.ones((2, 4), dtype=torch.bfloat16)

    out = attn.forward(positions, hidden)

    assert len(calls) == 1
    assert glm_attn._Q_A_NORM_QUANT_FAILED is False
    assert q_b_inputs == [(q_int8, q_scales, torch.bfloat16)]
    assert out is final_out
