# SPDX-License-Identifier: Apache-2.0
"""Pixtral uses the upstream vision block and the shared ILU encoder attention."""

from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch
from vllm import ModelRegistry
from vllm.model_executor.custom_op import maybe_get_oot_by_class
from vllm.model_executor.models import pixtral
from vllm.v1.attention.backends.registry import AttentionBackendEnum

from vllm_iluvatar.model_executor.layers.attention import mm_encoder_attention as ilu_mm


def test_pixtral_registration():
    model = ModelRegistry._try_load_model_cls("PixtralForConditionalGeneration")
    assert model is pixtral.PixtralForConditionalGeneration
    assert maybe_get_oot_by_class(pixtral.MMEncoderAttention) is (
        ilu_mm.IluMMEncoderAttention
    )


@pytest.mark.parametrize("level", [0, 1, 2])
@patch.dict("vllm.model_executor.models.config.MODELS_CONFIG_MAP")
def test_pixtral_vit_config(monkeypatch, level):
    from vllm.config import ModelConfig, VllmConfig
    from vllm.model_executor.models.config import MODELS_CONFIG_MAP

    from vllm_iluvatar import envs, ilu_register
    from vllm_iluvatar.models.pixtral.config import PixtralConfig

    arch = "PixtralForConditionalGeneration"
    package = "vllm_iluvatar.models.pixtral"
    assert package in ilu_register._OOT_MODEL_PACKAGES
    monkeypatch.setattr(ilu_register, "_OOT_MODEL_PACKAGES", [package])
    MODELS_CONFIG_MAP.pop(arch, None)
    expected = {**MODELS_CONFIG_MAP, arch: PixtralConfig}
    for _ in range(2):
        ilu_register._register_models()
        assert expected == MODELS_CONFIG_MAP

    def verify(architecture):
        model = SimpleNamespace(
            architecture=architecture, is_hybrid=False, convert_type="none"
        )
        ModelConfig._try_verify_and_update_model_config(model)
        VllmConfig.try_verify_and_update_config(SimpleNamespace(model_config=model))

    monkeypatch.setitem(vars(envs), "VLLM_ILU_VIT_ATTN_OPT_LEVEL", level)
    if level == 0:
        verify(arch)
    else:
        with pytest.raises(ValueError, match="VLLM_ILU_VIT_ATTN_OPT_LEVEL=0"):
            verify(arch)

    verify(None)
    verify("LlavaForConditionalGeneration")
    assert level == envs.VLLM_ILU_VIT_ATTN_OPT_LEVEL


def _run_block(x, encoder, cu, maximum, lengths):
    # Avoid distributed projection initialization. Zero Q/K make attention
    # uniform within each image, so mixing images changes the expected result.
    attention = object.__new__(pixtral.Attention)
    torch.nn.Module.__init__(attention)
    attention.n_heads = 16
    attention.head_dim = 64
    attention.qkv_proj = lambda t: (torch.cat((t * 0, t * 0, t), dim=-1), None)
    attention.o_proj = lambda t: (t, None)
    attention.attn = encoder
    block = SimpleNamespace(
        attention=attention,
        attention_norm=torch.nn.Identity(),
        ffn_norm=torch.nn.Identity(),
        feed_forward=torch.nn.Identity(),
    )
    freqs = torch.ones(x.shape[1], 32, dtype=torch.complex64, device=x.device)
    return pixtral.TransformerBlock.forward(block, x, freqs, cu, maximum, lengths)


def test_pixtral_forwards_image_boundaries():
    cu = torch.tensor([0, 4, 12], dtype=torch.int32)
    maximum = torch.tensor(8)
    lengths = torch.tensor([4, 8], dtype=torch.int32)

    def encoder(q, k, v, *, cu_seqlens, max_seqlen, sequence_lengths):
        assert cu_seqlens is cu
        assert max_seqlen is maximum
        assert sequence_lengths is lengths
        return v

    x = torch.ones(1, 12, 1024)
    torch.testing.assert_close(_run_block(x, encoder, cu, maximum, lengths), 4 * x)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires GPU")
def test_pixtral_bf16_images_are_isolated(monkeypatch):
    monkeypatch.setattr(ilu_mm.envs, "VLLM_ILU_VIT_ATTN_OPT_LEVEL", 0)
    encoder = object.__new__(ilu_mm.IluMMEncoderAttention)
    torch.nn.Module.__init__(encoder)
    encoder.num_heads = encoder.num_kv_heads = 16
    encoder.head_size = 64
    encoder.scale = 64**-0.5
    encoder.fp8_enabled = False
    encoder.attn_backend = AttentionBackendEnum.FLASH_ATTN
    encoder.is_flash_attn_backend = True
    x = torch.ones(1, 12, 1024, dtype=torch.bfloat16, device="cuda")
    x[:, 4:] = -1
    cu = torch.tensor([0, 4, 12], dtype=torch.int32, device=x.device)
    out = _run_block(x, encoder.forward_cuda, cu, torch.tensor(8), None)
    # Identity FFN doubles the residual sum of input and per-image mean.
    torch.testing.assert_close(out, 4 * x)
