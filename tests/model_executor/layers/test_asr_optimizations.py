# SPDX-License-Identifier: Apache-2.0
"""Correctness coverage for Qwen3-ASR LayerNorm and FP8 projection paths."""

from __future__ import annotations

import torch
import torch.nn.functional as F
from conftest import requires_corex30

from vllm_iluvatar.model_executor.layers.layernorm import (
    IluLayerNorm,
    convert_layer_norms_,
)
from vllm_iluvatar.model_executor.layers.utils import default_unquantized_gemm
from vllm_iluvatar.model_executor.layers.vocab_parallel_embedding import fp8_lm_head

pytestmark = requires_corex30


def test_convert_layer_norms_preserves_state() -> None:
    module = torch.nn.Sequential(torch.nn.LayerNorm(8))
    weight = module[0].weight
    bias = module[0].bias

    assert convert_layer_norms_(module) == 1
    assert type(module[0]) is IluLayerNorm
    assert module[0].weight is weight
    assert module[0].bias is bias

    x = torch.randn(4, 8)
    torch.testing.assert_close(module(x), F.layer_norm(x, (8,), weight, bias))


@torch.inference_mode()
def test_audio_layer_norm_matches_torch() -> None:
    layer = IluLayerNorm(1024, device="cuda", dtype=torch.bfloat16)
    x = torch.randn(257, 1024, device="cuda", dtype=torch.bfloat16)

    actual = layer(x)
    expected = F.layer_norm(
        x.float(), (1024,), layer.weight.float(), layer.bias.float()
    )
    torch.testing.assert_close(actual.float(), expected, atol=2e-2, rtol=2e-2)


@torch.inference_mode()
def test_prefill_fp8_gemm_matches_fp32(monkeypatch) -> None:
    monkeypatch.setenv("VLLM_ILU_PREFILL_FP8_GEMM", "1")
    layer = torch.nn.Linear(
        1024,
        2048,
        bias=True,
        device="cuda",
        dtype=torch.bfloat16,
    )
    x = torch.randn(32, 1024, device="cuda", dtype=torch.bfloat16) * 0.1

    actual = default_unquantized_gemm(layer, x, layer.weight, layer.bias)
    expected = F.linear(x.float(), layer.weight.float(), layer.bias.float())
    torch.testing.assert_close(actual.float(), expected, atol=1e-1, rtol=1e-1)


@torch.inference_mode()
def test_decode_fp8_gemv_matches_fp32(monkeypatch) -> None:
    monkeypatch.setenv("VLLM_ILU_PREFILL_FP8_GEMM", "1")
    layer = torch.nn.Linear(
        1024,
        2048,
        bias=True,
        device="cuda",
        dtype=torch.bfloat16,
    )
    x = torch.randn(4, 1024, device="cuda", dtype=torch.bfloat16) * 0.1

    actual = default_unquantized_gemm(layer, x, layer.weight, layer.bias)
    expected = F.linear(x.float(), layer.weight.float(), layer.bias.float())
    torch.testing.assert_close(actual.float(), expected, atol=1e-1, rtol=1e-1)
    assert layer._ilu_fp8_w.dtype == torch.float8_e4m3fn


@torch.inference_mode()
def test_lm_head_fp8_reuses_weight_cache() -> None:
    layer = torch.nn.Linear(
        1024,
        4096,
        bias=False,
        device="cuda",
        dtype=torch.bfloat16,
    )
    x = torch.randn(8, 1024, device="cuda", dtype=torch.bfloat16) * 0.1

    actual = fp8_lm_head(layer, x, None)
    cached_weight = layer._ilu_fp8_w
    expected = F.linear(x.float(), layer.weight.float())
    torch.testing.assert_close(actual.float(), expected, atol=1e-1, rtol=1e-1)

    fp8_lm_head(layer, x, None)
    assert layer._ilu_fp8_w is cached_weight


@torch.inference_mode()
def test_decode_fp8_gemv_can_be_disabled(monkeypatch) -> None:
    monkeypatch.setenv("VLLM_ILU_PREFILL_FP8_GEMM", "1")
    monkeypatch.setenv("VLLM_ILU_DECODE_FP8_GEMV", "0")
    layer = torch.nn.Linear(
        1024,
        2048,
        bias=False,
        device="cuda",
        dtype=torch.bfloat16,
    )
    x = torch.randn(4, 1024, device="cuda", dtype=torch.bfloat16) * 0.1

    actual = default_unquantized_gemm(layer, x, layer.weight, None)
    expected = F.linear(x.float(), layer.weight.float())
    torch.testing.assert_close(actual.float(), expected, atol=5e-2, rtol=5e-2)
    assert not hasattr(layer, "_ilu_fp8_w")
