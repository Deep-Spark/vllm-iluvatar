# SPDX-License-Identifier: Apache-2.0
"""Correctness and dispatch coverage for LayerNorm and opt-in FP8 projections."""

from __future__ import annotations

import ixformer.inference.functions as ixf_ops
import pytest
import torch
import torch.nn.functional as F
import vllm.model_executor.layers.vocab_parallel_embedding as vpe
import vllm.model_executor.parameter as parameter_module
from conftest import requires_corex30
from ixformer.inference.backend_registry import set_cuda_arch_override

from vllm_iluvatar.ilu_patch.general_patches.layers import patch_layer_utils
from vllm_iluvatar.ilu_patch.general_patches.quantization import patch_lm_head_fp8
from vllm_iluvatar.model_executor.layers.layernorm import (
    IluLayerNorm,
    convert_layer_norms_,
)
from vllm_iluvatar.model_executor.layers.utils import (
    default_unquantized_gemm,
    invalidate_fp8_weight_cache,
    process_unquantized_weights_after_loading,
)
from vllm_iluvatar.model_executor.layers.vocab_parallel_embedding import (
    _can_use_fp8_lm_head,
    fp8_lm_head,
    maybe_prequant_lm_head,
)

pytestmark = requires_corex30


@pytest.fixture
def single_tp_embedding_env(monkeypatch):
    patch_layer_utils.register()
    patch_lm_head_fp8.register()
    monkeypatch.setattr(vpe, "get_tensor_model_parallel_rank", lambda: 0)
    monkeypatch.setattr(vpe, "get_tensor_model_parallel_world_size", lambda: 1)
    monkeypatch.setattr(parameter_module, "get_tensor_model_parallel_rank", lambda: 0)
    monkeypatch.setattr(
        parameter_module, "get_tensor_model_parallel_world_size", lambda: 1
    )


@pytest.fixture(autouse=True)
def reset_arch_override():
    set_cuda_arch_override(None)
    yield
    set_cuda_arch_override(None)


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
def test_linear_fp8_switch_off_and_shape_boundary_dispatch(monkeypatch) -> None:
    layer = torch.nn.Linear(
        256,
        128,
        bias=True,
        device="cuda",
        dtype=torch.bfloat16,
    )
    calls: list[str] = []

    orig_linear = ixf_ops.linear
    orig_gemv = ixf_ops.per_channel_gemv_bf16_fp8_bf16
    orig_gemm = ixf_ops.fp8_per_channel_mm

    def spy_linear(*args, **kwargs):
        calls.append("linear")
        return orig_linear(*args, **kwargs)

    def spy_gemv(*args, **kwargs):
        calls.append("gemv")
        return orig_gemv(*args, **kwargs)

    def spy_gemm(*args, **kwargs):
        calls.append("gemm")
        return orig_gemm(*args, **kwargs)

    monkeypatch.setattr(ixf_ops, "linear", spy_linear)
    monkeypatch.setattr(ixf_ops, "per_channel_gemv_bf16_fp8_bf16", spy_gemv)
    monkeypatch.setattr(ixf_ops, "fp8_per_channel_mm", spy_gemm)

    # 1. Default OFF: both low-M and high-M stay on BF16 linear without caching FP8.
    monkeypatch.delenv("VLLM_ILU_LINEAR_FP8", raising=False)
    for m in (1, 4, 16, 32):
        x = torch.randn(m, 256, device="cuda", dtype=torch.bfloat16) * 0.1
        default_unquantized_gemm(layer, x, layer.weight, layer.bias)
    assert calls == ["linear", "linear", "linear", "linear"]
    assert not hasattr(layer, "_ilu_fp8_w")

    # 2. Enabled: M=1..5 -> GEMV, M=6..16 -> BF16 linear, M>=17 -> FP8 GEMM.
    calls.clear()
    monkeypatch.setenv("VLLM_ILU_LINEAR_FP8", "1")
    monkeypatch.delenv("VLLM_ILU_LINEAR_FP8_GEMM_MIN_M", raising=False)
    expected_dispatch = {
        1: "gemv",
        5: "gemv",
        6: "linear",
        16: "linear",
        17: "gemm",
        32: "gemm",
    }
    for m, expected_op in expected_dispatch.items():
        calls.clear()
        x = torch.randn(m, 256, device="cuda", dtype=torch.bfloat16) * 0.1
        default_unquantized_gemm(layer, x, layer.weight, layer.bias)
        assert calls == [expected_op], f"M={m}: expected {expected_op}, got {calls}"

    # 3. Alignment / dtype boundaries for M<=5 fall back cleanly to linear:
    #    - FP16 input/weight at M=4 (GEMV is BF16-only, M<=16 so GEMM off)
    #    - N not divisible by 32 at M=4
    fp16_layer = torch.nn.Linear(
        256, 128, bias=False, device="cuda", dtype=torch.float16
    )
    calls.clear()
    x_fp16 = torch.randn(4, 256, device="cuda", dtype=torch.float16) * 0.1
    default_unquantized_gemm(fp16_layer, x_fp16, fp16_layer.weight, None)
    assert calls == ["linear"]

    odd_n_layer = torch.nn.Linear(
        256, 96 + 16, bias=False, device="cuda", dtype=torch.bfloat16
    )
    calls.clear()
    x_bf16 = torch.randn(4, 256, device="cuda", dtype=torch.bfloat16) * 0.1
    default_unquantized_gemm(odd_n_layer, x_bf16, odd_n_layer.weight, None)
    assert calls == ["linear"]

    # 4. Non-ivcore30 arch (ivcore11) falls back to native W16A16 linear.
    set_cuda_arch_override("ivcore11")
    calls.clear()
    for m in (4, 32):
        x = torch.randn(m, 256, device="cuda", dtype=torch.bfloat16) * 0.1
        default_unquantized_gemm(layer, x, layer.weight, layer.bias)
    assert calls == ["linear", "linear"]


@torch.inference_mode()
def test_linear_fp8_short_prefill_and_mixed_batch_accuracy_vs_bf16(
    monkeypatch,
) -> None:
    monkeypatch.setenv("VLLM_ILU_LINEAR_FP8", "1")
    torch.manual_seed(0)
    layer = torch.nn.Linear(
        1024,
        2048,
        bias=True,
        device="cuda",
        dtype=torch.bfloat16,
    )

    # Short prefill (3D [1, M, K] with M=3) hitting fused FP8 GEMV.
    short_prefill = torch.randn(1, 3, 1024, device="cuda", dtype=torch.bfloat16) * 0.2
    out_short = default_unquantized_gemm(layer, short_prefill, layer.weight, layer.bias)
    ref_short = F.linear(short_prefill, layer.weight, layer.bias)
    cos_short = F.cosine_similarity(
        out_short.float().reshape(-1), ref_short.float().reshape(-1), dim=0
    )
    assert cos_short.item() > 0.999
    torch.testing.assert_close(
        out_short.float(), ref_short.float(), atol=1e-1, rtol=1e-1
    )

    # Mixed ragged batch (e.g. 3-token short prefill + 2 decode tokens -> M=5 GEMV,
    # and 24-token prefill + 4 decode tokens -> M=28 GEMM) with distinct scales.
    prefill_part = torch.randn(3, 1024, device="cuda", dtype=torch.bfloat16) * 0.5
    decode_part = torch.randn(2, 1024, device="cuda", dtype=torch.bfloat16) * 0.05
    mixed_small = torch.cat([prefill_part, decode_part], dim=0)
    out_mixed_small = default_unquantized_gemm(
        layer, mixed_small, layer.weight, layer.bias
    )
    ref_mixed_small = F.linear(mixed_small, layer.weight, layer.bias)
    for row in range(mixed_small.shape[0]):
        row_cos = F.cosine_similarity(
            out_mixed_small[row].float(), ref_mixed_small[row].float(), dim=0
        )
        assert row_cos.item() > 0.999
    torch.testing.assert_close(
        out_mixed_small.float(), ref_mixed_small.float(), atol=1.5e-1, rtol=1e-1
    )

    mixed_large = torch.cat(
        [
            torch.randn(24, 1024, device="cuda", dtype=torch.bfloat16) * 0.4,
            torch.randn(4, 1024, device="cuda", dtype=torch.bfloat16) * 0.05,
        ],
        dim=0,
    )
    out_mixed_large = default_unquantized_gemm(
        layer, mixed_large, layer.weight, layer.bias
    )
    ref_mixed_large = F.linear(mixed_large, layer.weight, layer.bias)
    cos_large = F.cosine_similarity(
        out_mixed_large.float().reshape(-1),
        ref_mixed_large.float().reshape(-1),
        dim=0,
    )
    assert cos_large.item() > 0.999
    torch.testing.assert_close(
        out_mixed_large.float(), ref_mixed_large.float(), atol=1.5e-1, rtol=1e-1
    )


def test_lm_head_fp8_skips_fp32_and_cpu_weights(
    monkeypatch, single_tp_embedding_env
) -> None:
    monkeypatch.setenv("VLLM_ILU_LM_HEAD_FP8", "1")

    # CUDA FP32 ParallelLMHead weight must NOT raise TypeError at load or forward.
    fp32_head = vpe.ParallelLMHead(128, 256, params_dtype=torch.float32).cuda()
    torch.nn.init.normal_(fp32_head.weight, std=0.02)
    fp32_head.quant_method.process_weights_after_loading(fp32_head)
    assert not hasattr(fp32_head, "_ilu_fp8_w")

    x_bf16 = torch.randn(4, 256, device="cuda", dtype=torch.bfloat16)
    assert _can_use_fp8_lm_head(fp32_head, x_bf16) is False
    out = fp32_head.quant_method.apply(fp32_head, x_bf16)
    assert out.shape == (4, 128)
    assert not hasattr(fp32_head, "_ilu_fp8_w")

    # CPU BF16 ParallelLMHead weight must also be skipped cleanly.
    cpu_head = vpe.ParallelLMHead(128, 256, params_dtype=torch.bfloat16)
    maybe_prequant_lm_head(cpu_head)
    assert not hasattr(cpu_head, "_ilu_fp8_w")
    assert _can_use_fp8_lm_head(cpu_head, x_bf16) is False


@torch.inference_mode()
def test_lm_head_prequant_skips_untied_embedding_and_supports_tied_models(
    monkeypatch, single_tp_embedding_env
) -> None:
    monkeypatch.setenv("VLLM_ILU_LM_HEAD_FP8", "1")

    # 1. Untied embed_tokens + ParallelLMHead: only ParallelLMHead caches FP8.
    embed = vpe.VocabParallelEmbedding(256, 128, params_dtype=torch.bfloat16).cuda()
    head = vpe.ParallelLMHead(256, 128, params_dtype=torch.bfloat16).cuda()
    torch.nn.init.normal_(embed.weight, std=0.05)
    torch.nn.init.normal_(head.weight, std=0.05)

    embed.quant_method.process_weights_after_loading(embed)
    head.quant_method.process_weights_after_loading(head)

    assert not hasattr(embed, "_ilu_fp8_w")
    assert hasattr(head, "_ilu_fp8_w")
    token_ids = torch.tensor([1, 7, 42], device="cuda")
    _ = embed(token_ids)
    assert not hasattr(embed, "_ilu_fp8_w")

    # 2. Tied model via ParallelLMHead.tie_weights(embed_tokens):
    #    embed_tokens still has no duplicate copy; tied_head holds one FP8 copy.
    tied_embed = vpe.VocabParallelEmbedding(
        256, 128, params_dtype=torch.bfloat16
    ).cuda()
    torch.nn.init.normal_(tied_embed.weight, std=0.05)
    tied_head = vpe.ParallelLMHead(256, 128, params_dtype=torch.bfloat16).cuda()
    tied_head = tied_head.tie_weights(tied_embed)

    tied_embed.quant_method.process_weights_after_loading(tied_embed)
    tied_head.quant_method.process_weights_after_loading(tied_head)

    assert tied_head.weight is tied_embed.weight
    assert not hasattr(tied_embed, "_ilu_fp8_w")
    assert hasattr(tied_head, "_ilu_fp8_w")

    x = torch.randn(4, 128, device="cuda", dtype=torch.bfloat16) * 0.1
    logits = tied_head.quant_method.apply(tied_head, x)
    expected = F.linear(x.float(), tied_embed.weight.float())
    torch.testing.assert_close(logits.float(), expected, atol=1e-1, rtol=1e-1)

    # 3. Tied model that passes VocabParallelEmbedding directly to apply():
    #    no load-time cache, lazy cache built on first logits projection.
    direct_embed = vpe.VocabParallelEmbedding(
        256, 128, params_dtype=torch.bfloat16
    ).cuda()
    torch.nn.init.normal_(direct_embed.weight, std=0.05)
    direct_embed.quant_method.process_weights_after_loading(direct_embed)
    assert not hasattr(direct_embed, "_ilu_fp8_w")

    direct_logits = direct_embed.quant_method.apply(direct_embed, x)
    assert hasattr(direct_embed, "_ilu_fp8_w")
    torch.testing.assert_close(
        direct_logits.float(),
        F.linear(x.float(), direct_embed.weight.float()),
        atol=1e-1,
        rtol=1e-1,
    )


@torch.inference_mode()
def test_lm_head_fp8_default_off_and_ivcore11_fallback(
    monkeypatch, single_tp_embedding_env
) -> None:
    head = vpe.ParallelLMHead(256, 128, params_dtype=torch.bfloat16).cuda()
    torch.nn.init.normal_(head.weight, std=0.05)
    x = torch.randn(4, 128, device="cuda", dtype=torch.bfloat16) * 0.1

    # Default OFF: no prequant and forward uses BF16 path.
    monkeypatch.delenv("VLLM_ILU_LM_HEAD_FP8", raising=False)
    head.quant_method.process_weights_after_loading(head)
    assert not hasattr(head, "_ilu_fp8_w")
    assert _can_use_fp8_lm_head(head, x) is False

    # Enabled on ivcore11: native FP8 backend check rejects prequant & forward.
    monkeypatch.setenv("VLLM_ILU_LM_HEAD_FP8", "1")
    set_cuda_arch_override("ivcore11")
    head.quant_method.process_weights_after_loading(head)
    assert not hasattr(head, "_ilu_fp8_w")
    assert _can_use_fp8_lm_head(head, x) is False
    out = head.quant_method.apply(head, x)
    torch.testing.assert_close(
        out.float(), F.linear(x.float(), head.weight.float()), atol=5e-2, rtol=5e-2
    )
    assert not hasattr(head, "_ilu_fp8_w")


def test_inplace_copy_weight_update_refreshes_linear_and_lm_head_logits(
    monkeypatch, single_tp_embedding_env
) -> None:
    monkeypatch.setenv("VLLM_ILU_LINEAR_FP8", "1")
    monkeypatch.setenv("VLLM_ILU_LM_HEAD_FP8", "1")
    torch.manual_seed(42)

    # 1. Linear layer: warm cache at M=4 (GEMV), mutate in-place via copy_(),
    #    verify both post-reload hook and direct copy_() update outputs.
    linear = torch.nn.Linear(256, 128, bias=False, device="cuda", dtype=torch.bfloat16)
    torch.nn.init.constant_(linear.weight, 0.1)
    x_small = torch.ones(4, 256, device="cuda", dtype=torch.bfloat16) * 0.1
    x_large = torch.ones(32, 256, device="cuda", dtype=torch.bfloat16) * 0.1

    old_ptr = linear.weight.data_ptr()
    out_before = default_unquantized_gemm(linear, x_small, linear.weight, None)
    assert hasattr(linear, "_ilu_fp8_w")

    with torch.no_grad():
        linear.weight.copy_(torch.full_like(linear.weight, -0.2))
    assert linear.weight.data_ptr() == old_ptr
    process_unquantized_weights_after_loading(object(), linear)
    assert not hasattr(linear, "_ilu_fp8_w")

    out_after_small = default_unquantized_gemm(linear, x_small, linear.weight, None)
    out_after_large = default_unquantized_gemm(linear, x_large, linear.weight, None)
    expected_small = F.linear(x_small.float(), linear.weight.float())
    expected_large = F.linear(x_large.float(), linear.weight.float())
    assert not torch.allclose(out_before.float(), out_after_small.float())
    torch.testing.assert_close(
        out_after_small.float(), expected_small, atol=1e-1, rtol=1e-1
    )
    torch.testing.assert_close(
        out_after_large.float(), expected_large, atol=1e-1, rtol=1e-1
    )

    # Even ifweight.data.copy_ bypasses _version, invalidate_fp8_weight_cache clears it.
    linear.weight.data.copy_(torch.full_like(linear.weight, 0.3))
    assert linear.weight.data_ptr() == old_ptr
    invalidate_fp8_weight_cache(linear)
    out_data_copy = default_unquantized_gemm(linear, x_small, linear.weight, None)
    torch.testing.assert_close(
        out_data_copy.float(),
        F.linear(x_small.float(), linear.weight.float()),
        atol=1e-1,
        rtol=1e-1,
    )

    # 2. Tied ParallelLMHead: copy_() into shared embed_tokens.weight + reload
    #    refreshes logits immediately with unchanged data_ptr.
    embed = vpe.VocabParallelEmbedding(128, 256, params_dtype=torch.bfloat16).cuda()
    lm_head = vpe.ParallelLMHead(128, 256, params_dtype=torch.bfloat16).cuda()
    lm_head = lm_head.tie_weights(embed)
    with torch.no_grad():
        embed.weight.copy_(torch.randn_like(embed.weight) * 0.05)
    embed.quant_method.process_weights_after_loading(embed)
    lm_head.quant_method.process_weights_after_loading(lm_head)

    head_ptr = lm_head.weight.data_ptr()
    logits_before = lm_head.quant_method.apply(lm_head, x_small)

    new_vocab_w = -embed.weight.detach().clone() * 1.5
    with torch.no_grad():
        embed.weight.copy_(new_vocab_w)
    assert lm_head.weight.data_ptr() == head_ptr
    embed.quant_method.process_weights_after_loading(embed)

    logits_after = lm_head.quant_method.apply(lm_head, x_small)
    expected_logits = F.linear(x_small.float(), new_vocab_w.float())
    assert not torch.allclose(logits_before.float(), logits_after.float())
    torch.testing.assert_close(
        logits_after.float(), expected_logits, atol=1e-1, rtol=1e-1
    )


@pytest.mark.parametrize("arch", [None, "ivcore11"])
def test_linear_fp8_torch_compile_fullgraph_cold_and_warm_cache(
    monkeypatch, arch
) -> None:
    monkeypatch.setenv("VLLM_ILU_LINEAR_FP8", "1")
    torch._dynamo.reset()

    for m in (4, 32):
        # 1. Cold cache: compile before any eager FP8 cache exists.
        set_cuda_arch_override(arch)
        cold_layer = torch.nn.Linear(
            256, 128, bias=True, device="cuda", dtype=torch.bfloat16
        )
        x = torch.randn(m, 256, device="cuda", dtype=torch.bfloat16) * 0.1
        compiled_cold = torch.compile(
            lambda inp, mod=cold_layer: default_unquantized_gemm(
                mod, inp, mod.weight, mod.bias
            ),
            backend="eager",
            fullgraph=True,
            dynamic=False,
        )
        out_cold = compiled_cold(x)
        ref_cold = F.linear(
            x.float(), cold_layer.weight.float(), cold_layer.bias.float()
        )
        torch.testing.assert_close(out_cold.float(), ref_cold, atol=5e-2, rtol=5e-2)

        # 2. Warm cache: build FP8 cache in eager on ivcore30 first, then compile.
        set_cuda_arch_override(None)
        warm_layer = torch.nn.Linear(
            256, 128, bias=True, device="cuda", dtype=torch.bfloat16
        )
        _ = default_unquantized_gemm(warm_layer, x, warm_layer.weight, warm_layer.bias)
        assert hasattr(warm_layer, "_ilu_fp8_w")

        set_cuda_arch_override(arch)
        compiled_warm = torch.compile(
            lambda inp, mod=warm_layer: default_unquantized_gemm(
                mod, inp, mod.weight, mod.bias
            ),
            backend="eager",
            fullgraph=True,
            dynamic=False,
        )
        out_warm = compiled_warm(x)
        ref_warm = F.linear(
            x.float(), warm_layer.weight.float(), warm_layer.bias.float()
        )
        torch.testing.assert_close(out_warm.float(), ref_warm, atol=5e-2, rtol=5e-2)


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


@pytest.mark.parametrize("arch", [None, "ivcore11"])
@pytest.mark.parametrize("fp8_flag", ["0", "1"])
@pytest.mark.parametrize("x_dtype", [torch.bfloat16, torch.float16])
def test_mixed_type_linear_eager_matches_torch_compile_fullgraph(
    monkeypatch: pytest.MonkeyPatch,
    arch: str | None,
    fp8_flag: str,
    x_dtype: torch.dtype,
) -> None:
    torch._dynamo.reset()
    monkeypatch.setenv("VLLM_ILU_LINEAR_FP8", fp8_flag)
    set_cuda_arch_override(arch)

    layer = torch.nn.Linear(256, 128, bias=False, device="cuda", dtype=torch.float32)
    torch.nn.init.ones_(layer.weight)
    x = torch.ones((4, 256), device="cuda", dtype=x_dtype)

    eager_out = default_unquantized_gemm(layer, x, layer.weight, None)
    assert eager_out.dtype == torch.float32
    assert torch.all(eager_out == 256.0)

    compiled_fn = torch.compile(
        lambda inp: default_unquantized_gemm(layer, inp, layer.weight, None),
        backend="eager",
        fullgraph=True,
        dynamic=False,
    )
    compiled_out = compiled_fn(x)
    assert compiled_out.dtype == eager_out.dtype
    assert torch.equal(compiled_out, eager_out)


@pytest.mark.parametrize("is_draft", [False, True])
def test_worker_finish_weight_update_and_reload_clear_inference_mode_fp8_cache(
    single_tp_embedding_env,
    monkeypatch: pytest.MonkeyPatch,
    is_draft: bool,
) -> None:
    from types import SimpleNamespace

    from vllm.v1.worker.gpu_worker import Worker

    from vllm_iluvatar.model_executor.layers.utils import _get_or_create_fp8_weight
    from vllm_iluvatar.v1.worker.gpu_worker import IluWorker

    monkeypatch.setenv("VLLM_ILU_LINEAR_FP8", "1")
    monkeypatch.setenv("VLLM_ILU_LM_HEAD_FP8", "1")
    monkeypatch.setattr(Worker, "finish_weight_update", lambda self: None)
    monkeypatch.setattr(Worker, "reload_weights", lambda self, *a, **kw: None)

    class _ToyModel(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.linear = torch.nn.Linear(
                256, 128, bias=False, device="cuda", dtype=torch.bfloat16
            )
            self.embed_tokens = vpe.VocabParallelEmbedding(
                512, 256, params_dtype=torch.bfloat16
            ).cuda()
            self.lm_head = vpe.ParallelLMHead(
                512, 256, params_dtype=torch.bfloat16
            ).cuda()
            self.lm_head = self.lm_head.tie_weights(self.embed_tokens)

    with torch.inference_mode():
        target_model = _ToyModel()
        other_model = _ToyModel()
        torch.nn.init.ones_(target_model.linear.weight)
        torch.nn.init.ones_(target_model.embed_tokens.weight)
        torch.nn.init.ones_(other_model.linear.weight)
        assert target_model.linear.weight.is_inference()
        assert target_model.lm_head.weight.is_inference()

        x_gemv = torch.ones((4, 256), device="cuda", dtype=torch.bfloat16)
        x_gemm = torch.ones((32, 256), device="cuda", dtype=torch.bfloat16)
        _ = default_unquantized_gemm(
            target_model.linear, x_gemv, target_model.linear.weight, None
        )
        _ = target_model.lm_head.quant_method.apply(target_model.lm_head, x_gemv)
        _ = default_unquantized_gemm(
            other_model.linear, x_gemv, other_model.linear.weight, None
        )

        old_w_fp8 = target_model.linear._ilu_fp8_w
        assert old_w_fp8.float().abs().max().item() == 448.0
        orig_linear_ptr = target_model.linear.weight.data_ptr()
        orig_head_ptr = target_model.lm_head.weight.data_ptr()

        # In-place zero / update inside inference_mode (version stays -1, ptr unchanged).
        target_model.linear.weight.zero_()
        target_model.embed_tokens.weight.fill_(-0.25)
        assert target_model.linear.weight.data_ptr() == orig_linear_ptr
        assert target_model.lm_head.weight.data_ptr() == orig_head_ptr

        worker = object.__new__(IluWorker)
        worker._weight_update_is_draft = is_draft
        worker.model_runner = SimpleNamespace(
            get_model=(lambda: other_model if is_draft else target_model),
            get_draft_model=(lambda: target_model if is_draft else other_model),
        )
        worker.finish_weight_update()

        assert not hasattr(target_model.linear, "_ilu_fp8_w")
        assert not hasattr(target_model.lm_head, "_ilu_fp8_w")
        assert hasattr(other_model.linear, "_ilu_fp8_w")

        new_w_fp8, _ = _get_or_create_fp8_weight(
            target_model.linear, target_model.linear.weight
        )
        assert new_w_fp8 is not old_w_fp8
        assert new_w_fp8.float().abs().max().item() == 0.0

        out_gemv = default_unquantized_gemm(
            target_model.linear, x_gemv, target_model.linear.weight, None
        )
        out_gemm = default_unquantized_gemm(
            target_model.linear, x_gemm, target_model.linear.weight, None
        )
        out_head = target_model.lm_head.quant_method.apply(target_model.lm_head, x_gemv)
        assert torch.all(out_gemv == 0)
        assert torch.all(out_gemm == 0)
        torch.testing.assert_close(
            out_head.float(),
            F.linear(x_gemv.float(), target_model.lm_head.weight.float()),
            atol=1e-1,
            rtol=1e-1,
        )

        # Also verify reload_weights() clears cache when kernel-format copy_ bypasses post-load hooks.
        if not is_draft:
            target_model.linear.weight.fill_(0.5)
            worker.reload_weights()
            assert not hasattr(target_model.linear, "_ilu_fp8_w")
            out_reloaded = default_unquantized_gemm(
                target_model.linear, x_gemv, target_model.linear.weight, None
            )
            torch.testing.assert_close(
                out_reloaded.float(),
                torch.full_like(out_reloaded, 128.0, dtype=torch.float32),
                atol=1.0,
                rtol=2e-2,
            )


def test_linear_and_lm_head_fp8_hit_fast_paths_under_inductor_compile(
    single_tp_embedding_env,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    torch._dynamo.reset()
    monkeypatch.setenv("VLLM_ILU_LINEAR_FP8", "1")
    monkeypatch.delenv("VLLM_ILU_LINEAR_FP8_GEMM_MIN_M", raising=False)
    monkeypatch.setenv("VLLM_ILU_LM_HEAD_FP8", "1")

    calls: list[tuple[str, int]] = []
    orig_linear = ixf_ops.linear
    orig_gemv = ixf_ops.per_channel_gemv_bf16_fp8_bf16
    orig_gemm = ixf_ops.fp8_per_channel_mm

    def spy_linear(inp, *args, **kwargs):
        calls.append(("linear", inp.shape[0]))
        return orig_linear(inp, *args, **kwargs)

    def spy_gemv(inp, *args, **kwargs):
        calls.append(("gemv", inp.shape[0]))
        return orig_gemv(inp, *args, **kwargs)

    def spy_gemm(a_fp8, *args, **kwargs):
        calls.append(("gemm", a_fp8.shape[0]))
        return orig_gemm(a_fp8, *args, **kwargs)

    monkeypatch.setattr(ixf_ops, "linear", spy_linear)
    monkeypatch.setattr(ixf_ops, "per_channel_gemv_bf16_fp8_bf16", spy_gemv)
    monkeypatch.setattr(ixf_ops, "fp8_per_channel_mm", spy_gemm)

    with torch.inference_mode():
        layer = torch.nn.Linear(
            256, 128, bias=True, device="cuda", dtype=torch.bfloat16
        )
        head = vpe.ParallelLMHead(512, 256, params_dtype=torch.bfloat16).cuda()
        torch.nn.init.normal_(head.weight, std=0.05)
        head.quant_method.process_weights_after_loading(head)

        compiled_linear = torch.compile(
            lambda inp: default_unquantized_gemm(layer, inp, layer.weight, layer.bias),
            backend="inductor",
            fullgraph=True,
            dynamic=True,
        )
        compiled_head = torch.compile(
            lambda inp: head.quant_method.apply(head, inp),
            backend="inductor",
            fullgraph=True,
            dynamic=True,
        )

        calls.clear()
        for m, expected_op in ((1, "gemv"), (4, "gemv"), (12, "linear"), (32, "gemm")):
            x = torch.randn(m, 256, device="cuda", dtype=torch.bfloat16) * 0.1
            out = compiled_linear(x)
            ref = F.linear(x.float(), layer.weight.float(), layer.bias.float())
            torch.testing.assert_close(out.float(), ref, atol=5e-2, rtol=5e-2)
            assert calls[-1] == (expected_op, m)

        calls.clear()
        for m in (1, 8, 24):
            x = torch.randn(m, 256, device="cuda", dtype=torch.bfloat16) * 0.1
            logits = compiled_head(x)
            ref_logits = F.linear(x.float(), head.weight.float())
            torch.testing.assert_close(logits.float(), ref_logits, atol=1e-1, rtol=1e-1)
            assert calls[-1] == ("gemm", m)

        # In-place weight zero + invalidate_fp8_weight_cache updates compiled output too.
        layer.weight.zero_()
        layer.bias.zero_()
        invalidate_fp8_weight_cache(layer)
        x4 = torch.ones(4, 256, device="cuda", dtype=torch.bfloat16)
        assert torch.all(compiled_linear(x4) == 0)


@pytest.mark.parametrize("kind", ("gemv", "gemm", "tied_lm_head"))
@pytest.mark.parametrize("warm_cache", (True, False))
@torch.inference_mode()
def test_fp8_cuda_graph_replays_updated_weights(
    single_tp_embedding_env, monkeypatch, kind: str, warm_cache: bool
) -> None:
    from types import SimpleNamespace

    from vllm_iluvatar.model_executor.layers.utils import _COMPILED_FP8_WEIGHT_CACHE
    from vllm_iluvatar.v1.worker.gpu_worker import IluWorker

    monkeypatch.setenv("VLLM_ILU_LINEAR_FP8", "1")
    monkeypatch.setenv("VLLM_ILU_LM_HEAD_FP8", "1")
    worker = object.__new__(IluWorker)
    worker.vllm_config = SimpleNamespace()
    worker._weight_update_is_draft = kind == "tied_lm_head"

    if kind == "tied_lm_head":
        model = torch.nn.Module()
        model.embed = vpe.VocabParallelEmbedding(512, 256, params_dtype=torch.bfloat16)
        model.head = vpe.ParallelLMHead(512, 256, params_dtype=torch.bfloat16)
        model.cuda()
        model.head = model.head.tie_weights(model.embed)
        weight = model.embed.weight
        assert model.head.weight is weight

        def project(inp):
            return model.head.quant_method.apply(model.head, inp)
    else:
        model = torch.nn.Linear(256, 128, bias=False, dtype=torch.bfloat16).cuda()
        weight = model.weight

        def project(inp):
            return default_unquantized_gemm(model, inp, model.weight)

    inactive_model = torch.nn.Module()
    worker.model_runner = SimpleNamespace(
        get_model=lambda: inactive_model if worker._weight_update_is_draft else model,
        get_draft_model=lambda: model,
        reset_lora_state=lambda: None,
        reload_weights=lambda: weight.fill_(-0.25),
    )
    worker.weight_transfer_engine = SimpleNamespace(
        finish_weight_update=lambda: weight.zero_(),
        reset_weight_update_target=lambda: None,
    )
    worker._weight_update_active = True

    weight.fill_(1)
    m = 32 if kind == "gemm" else 4
    x = torch.ones((m, 256), device="cuda", dtype=torch.bfloat16)
    compiled = torch.compile(project, backend="inductor", fullgraph=True)
    warmup = torch.cuda.Stream()
    warmup.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(warmup):
        compiled(x)
    torch.cuda.current_stream().wait_stream(warmup)
    if not warm_cache:
        invalidate_fp8_weight_cache(model)

    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        out = compiled(x)
    if not warm_cache:
        assert id(weight) not in _COMPILED_FP8_WEIGHT_CACHE
    graph.replay()
    assert out.abs().max().item() > 0

    worker.finish_weight_update()
    graph.replay()
    torch.testing.assert_close(out, torch.zeros_like(out), atol=0, rtol=0)

    worker._weight_update_is_draft = False
    worker.reload_weights()
    graph.replay()
    torch.testing.assert_close(out, torch.full_like(out, -64), atol=1, rtol=0.02)
    torch.testing.assert_close(out, compiled(x), atol=0, rtol=0)


@torch.inference_mode()
def test_fp8_logits_preserves_quantized_head_method(
    single_tp_embedding_env, default_vllm_config, monkeypatch
) -> None:
    from types import SimpleNamespace

    from vllm.model_executor.layers.logits_processor import LogitsProcessor

    monkeypatch.setenv("VLLM_ILU_LM_HEAD_FP8", "1")
    head = vpe.ParallelLMHead(512, 256, params_dtype=torch.bfloat16).cuda()
    head.weight.fill_(1)
    x = torch.ones((4, 256), device="cuda", dtype=torch.bfloat16)
    expected = torch.full((4, 512), 7, device=x.device, dtype=x.dtype)
    head.quant_method = SimpleNamespace(apply=lambda layer, inp, bias: expected)

    processor = LogitsProcessor(vocab_size=512)
    assert processor._apply_head(head, x, None) is expected


@pytest.mark.parametrize("rows", [4, 32])
@torch.inference_mode()
def test_fp8_projection_accepts_unaligned_views(monkeypatch, rows):
    monkeypatch.setenv("VLLM_ILU_LINEAR_FP8", "1")
    monkeypatch.setenv("VLLM_ILU_LINEAR_FP8_GEMM_MIN_M", "16")
    device = "cuda"
    dtype = torch.bfloat16
    layer = torch.nn.Module()
    # The inner stride is one in both activations, but their row stride or
    # storage address violates IxFormer's native FP8 requirements.
    row_slice = torch.randn(rows, 257, device=device, dtype=dtype)[:, :256]
    offset_slice = torch.randn(rows * 256 + 1, device=device, dtype=dtype)[1:].view(
        rows, 256
    )
    weight = torch.randn(128 * 256 + 1, device=device, dtype=dtype)[1:].view(128, 256)
    bias = torch.randn(129, device=device, dtype=dtype)[1:]

    compiled = torch.compile(
        lambda x: default_unquantized_gemm(layer, x, weight, bias),
        backend="inductor",
        fullgraph=True,
    )
    for x in (row_slice, offset_slice):
        expected = default_unquantized_gemm(
            layer,
            x.clone(memory_format=torch.contiguous_format),
            weight.clone(),
            bias.clone(),
        )
        torch.testing.assert_close(
            default_unquantized_gemm(layer, x, weight, bias), expected
        )
        torch.testing.assert_close(compiled(x), expected)


@torch.inference_mode()
def test_fp8_lm_head_accepts_padded_rows(single_tp_embedding_env, monkeypatch):
    monkeypatch.setenv("VLLM_ILU_LM_HEAD_FP8", "1")
    dtype = torch.bfloat16
    head = vpe.ParallelLMHead(512, 256, params_dtype=dtype).cuda()
    head.weight.normal_(std=0.05)
    x = torch.randn(4, 257, device="cuda", dtype=dtype)[:, :256]
    expected = head.quant_method.apply(head, x.contiguous())
    torch.testing.assert_close(head.quant_method.apply(head, x), expected)


@torch.inference_mode()
def test_lm_head_fp8_respects_batch_invariance(
    single_tp_embedding_env, default_vllm_config, monkeypatch
):
    from vllm import envs as vllm_envs
    from vllm.model_executor.layers.logits_processor import LogitsProcessor

    monkeypatch.setenv("VLLM_ILU_LM_HEAD_FP8", "1")
    monkeypatch.setattr(vllm_envs, "VLLM_BATCH_INVARIANT", True)
    head = vpe.ParallelLMHead(512, 256, params_dtype=torch.bfloat16).cuda()
    x = torch.ones(4, 256, device="cuda", dtype=torch.bfloat16)
    invariant_logits = torch.full((4, 512), 7, device=x.device, dtype=x.dtype)
    monkeypatch.setattr(vpe, "linear_batch_invariant", lambda *args: invariant_logits)

    head.quant_method.process_weights_after_loading(head)
    assert not hasattr(head, "_ilu_fp8_w")
    assert head.quant_method.apply(head, x) is invariant_logits
    assert (
        LogitsProcessor(vocab_size=512)._apply_head(head, x, None) is invariant_logits
    )


@torch.inference_mode()
def test_fp8_lm_head_empty_batch_falls_back(single_tp_embedding_env, monkeypatch):
    monkeypatch.setenv("VLLM_ILU_LM_HEAD_FP8", "1")
    dtype = torch.bfloat16
    head = vpe.ParallelLMHead(512, 256, params_dtype=dtype).cuda()
    x = torch.empty(0, 256, device="cuda", dtype=dtype)

    def project(inp):
        return head.quant_method.apply(head, inp)

    expected = torch.empty(0, 512, device=x.device, dtype=x.dtype)
    torch.testing.assert_close(project(x), expected)
    torch.testing.assert_close(
        torch.compile(project, backend="eager", fullgraph=True)(x), expected
    )


@torch.inference_mode()
def test_level2_wake_refreshes_only_preserved_fp8_graph_weights(
    single_tp_embedding_env, monkeypatch
):
    from types import SimpleNamespace

    from vllm.v1.worker.gpu_worker import Worker

    from vllm_iluvatar.v1.worker.gpu_worker import IluWorker

    monkeypatch.setenv("VLLM_ILU_LM_HEAD_FP8", "1")
    model = torch.nn.Module()
    model.head = vpe.ParallelLMHead(512, 256, params_dtype=torch.bfloat16).cuda()
    model.other_head = vpe.ParallelLMHead(512, 256, params_dtype=torch.bfloat16).cuda()
    model.head.weight.fill_(1)
    model.other_head.weight.fill_(1)
    for head in (model.head, model.other_head):
        head.quant_method.process_weights_after_loading(head)
    x = torch.ones((4, 256), device="cuda", dtype=torch.bfloat16)

    def project():
        return model.head.quant_method.apply(model.head, x)

    warmup = torch.cuda.Stream()
    warmup.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(warmup):
        project()
    torch.cuda.current_stream().wait_stream(warmup)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        out = project()
    graph.replay()
    expected = out.clone()
    assert expected.abs().max().item() > 0

    worker = object.__new__(IluWorker)
    worker.vllm_config = SimpleNamespace(
        model_config=SimpleNamespace(enable_nccl_comm_suspend=False)
    )
    worker.model_runner = SimpleNamespace(model=model)
    worker._sleep_saved_parameters = {"head.weight": model.head.weight.cpu()}
    worker._sleep_saved_buffers = {}
    worker._sleep_saved_draft_buffers = {}
    worker.synchronize_device = torch.cuda.synchronize

    head_ptr = model.head._ilu_fp8_w.data_ptr()

    def simulate_remap(tags):
        if tags is None or "weights" in tags:
            for head in (model.head, model.other_head):
                head.weight.zero_()
                head._ilu_fp8_w.zero_()
                head._ilu_fp8_ws.zero_()

    monkeypatch.setattr(
        Worker,
        "sleep_mode_backend",
        property(lambda self: SimpleNamespace(resume=simulate_remap)),
    )

    worker.wake_up(["kv_cache"])
    assert "head.weight" in worker._sleep_saved_parameters
    worker.wake_up(["weights"])
    assert not worker._sleep_saved_parameters
    assert model.head._ilu_fp8_w.data_ptr() == head_ptr
    assert torch.count_nonzero(model.other_head._ilu_fp8_w.float()) == 0
    graph.replay()
    torch.testing.assert_close(out, expected, atol=0, rtol=0)


@pytest.mark.parametrize(
    ("reference_op", "rows"),
    (
        ("fp8_per_token_dynamic_scaled", 32),
        ("fp8_per_channel_mm", 32),
        ("per_channel_gemv_bf16_fp8_bf16", 4),
    ),
)
@torch.inference_mode()
def test_selected_reference_backend_bypasses_fp8(
    single_tp_embedding_env, monkeypatch, reference_op, rows
):
    from ixformer.inference.backend_registry import registry

    monkeypatch.setenv("VLLM_ILU_LINEAR_FP8", "1")
    monkeypatch.setenv("VLLM_ILU_LM_HEAD_FP8", "1")
    monkeypatch.setenv("VLLM_ILU_LINEAR_FP8_GEMM_MIN_M", "16")
    assert any(b != "torch" for b in registry.available_backends(reference_op))
    registry.set_backend(reference_op, "torch")

    def fail_quant(*args, **kwargs):
        pytest.fail("FP8 quantization ran despite selecting a reference backend")

    monkeypatch.setattr(ixf_ops, "fp8_per_token_dynamic_scaled", fail_quant)
    try:
        layer = torch.nn.Linear(
            256, 128, bias=False, device="cuda", dtype=torch.bfloat16
        )
        x = torch.ones((rows, 256), device="cuda", dtype=torch.bfloat16)
        layer.weight.fill_(1)

        def project(inp):
            return default_unquantized_gemm(layer, inp, layer.weight)

        expected = torch.full_like(x[:, :128], 256)
        torch.testing.assert_close(project(x), expected, atol=0, rtol=0)
        compiled = torch.compile(project, backend="eager", fullgraph=True)
        torch.testing.assert_close(compiled(x), expected, atol=0, rtol=0)

        if reference_op != "per_channel_gemv_bf16_fp8_bf16":
            head = vpe.ParallelLMHead(512, 256, params_dtype=torch.bfloat16).cuda()
            head.weight.fill_(1)
            head.quant_method.process_weights_after_loading(head)
            assert not hasattr(head, "_ilu_fp8_w")
            torch.testing.assert_close(
                head.quant_method.apply(head, x),
                torch.full((rows, 512), 256, device=x.device, dtype=x.dtype),
                atol=0,
                rtol=0,
            )
    finally:
        registry.reset_backend(reference_op)


@pytest.mark.parametrize("projection", ["linear", "lm_head"])
@torch.inference_mode()
def test_fp16_projection_preserves_finite_output(
    single_tp_embedding_env, monkeypatch, projection
):
    monkeypatch.setenv("VLLM_ILU_LINEAR_FP8", "1")
    monkeypatch.setenv("VLLM_ILU_LM_HEAD_FP8", "1")
    monkeypatch.setenv("VLLM_ILU_LINEAR_FP8_GEMM_MIN_M", "16")
    dtype = torch.float16
    x = torch.zeros(32, 256, device="cuda", dtype=dtype)
    bias = torch.full((128,), torch.finfo(dtype).max, device=x.device, dtype=dtype)

    if projection == "linear":
        layer = torch.nn.Linear(256, 128, bias=False, device=x.device, dtype=dtype)

        def project(inp):
            return default_unquantized_gemm(layer, inp, layer.weight, bias)

    else:
        layer = vpe.ParallelLMHead(128, 256, params_dtype=dtype).cuda()

        def project(inp):
            return layer.quant_method.apply(layer, inp, bias)

    layer.weight.zero_()
    if projection == "lm_head":
        layer.quant_method.process_weights_after_loading(layer)

    expected = bias.expand(x.shape[0], -1)
    torch.testing.assert_close(project(x), expected, atol=0, rtol=0)
    compiled = torch.compile(project, backend="eager", fullgraph=True)
    torch.testing.assert_close(compiled(x), expected, atol=0, rtol=0)
    assert not hasattr(layer, "_ilu_fp8_w")


@pytest.mark.parametrize(
    ("rows", "op_name", "linear_fp8"),
    [
        (4, "per_channel_gemv_bf16_fp8_bf16", "1"),
        (8, "linear", "1"),
        (8, "linear", "0"),
    ],
)
@torch.inference_mode()
def test_captured_projection_rejects_runtime_backend_change(
    monkeypatch, rows, op_name, linear_fp8
):
    from types import SimpleNamespace

    from ixformer.inference.backend_registry import registry
    from vllm.config import CompilationMode, CUDAGraphMode

    from vllm_iluvatar.model_executor.layers.fp8_backend_policy import (
        worker_projection_backend_policy,
    )

    monkeypatch.setenv("VLLM_ILU_LINEAR_FP8", linear_fp8)
    monkeypatch.setenv("VLLM_ILU_LM_HEAD_FP8", "0")
    monkeypatch.setenv("VLLM_ILU_LINEAR_FP8_GEMM_MIN_M", "16")
    monkeypatch.setattr(registry, "_user_override", registry._user_override.copy())
    monkeypatch.setattr(registry, "set_backend", registry.set_backend)
    monkeypatch.setattr(registry, "reset_backend", registry.reset_backend)
    monkeypatch.setattr(
        registry, "_vllm_ilu_frozen_projection_ops", None, raising=False
    )
    config = SimpleNamespace(
        model_config=SimpleNamespace(enforce_eager=False),
        compilation_config=SimpleNamespace(
            mode=CompilationMode.VLLM_COMPILE,
            cudagraph_mode=CUDAGraphMode.FULL_DECODE_ONLY,
        ),
    )

    with worker_projection_backend_policy(config):
        x = torch.ones((rows, 256), device="cuda", dtype=torch.bfloat16)
        layer = torch.nn.Linear(256, 128, bias=False, device="cuda", dtype=x.dtype)
        layer.weight.fill_(1)

        def project(inp):
            return default_unquantized_gemm(layer, inp, layer.weight)

        # The compiled FP8 dispatcher falls back to ordinary linear at M=8.
        run = project
        if rows == 8:
            run = torch.compile(project, backend="eager", fullgraph=True)
        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            run(x)
        torch.cuda.current_stream().wait_stream(stream)
        assert hasattr(layer, "_ilu_fp8_w") == (op_name != "linear")

        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            out = run(x)

        graph.replay()
        before = out.clone()
        with pytest.raises(RuntimeError, match="restart the worker"):
            registry.set_backend(op_name, "torch")
        graph.replay()
        torch.testing.assert_close(out, before, atol=0, rtol=0)

    del graph
    registry.set_backend(op_name, "torch")
    assert registry.resolve(op_name) == "torch"
