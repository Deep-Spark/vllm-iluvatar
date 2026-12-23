# SPDX-License-Identifier: Apache-2.0
"""INT8 MLA optional metadata must not alter the disabled/unsupported path."""

import importlib

import pytest
import torch

from vllm_iluvatar.models.hy_v4.flashmla_sparse import HYV4FlashMLASparseImpl

quant_ops = importlib.import_module(
    "ixformer.inference.functions.ops.data_quant.int8.scaled_int8_quant_for_attn"
)
sparse_ops = importlib.import_module(
    "ixformer.inference.functions.ops.attn.flash.int8.sparse_flash_attn_int8"
)


@pytest.mark.parametrize("enabled,heads", [(False, 64), (True, 64), (True, 32)])
def test_prefix_keyword_gate(monkeypatch, enabled, heads):
    monkeypatch.setenv("VLLM_ILU_HYV4_INT8_MLA_VALID_PREFIX", str(int(enabled)))
    impl = HYV4FlashMLASparseImpl.__new__(HYV4FlashMLASparseImpl)
    impl.hyv4_kv_cache_scale = torch.ones(1, 64, 2)
    impl.softmax_scale = 576**-0.5
    impl.attn_sink = torch.zeros(heads)
    indices = torch.zeros(2, 8, dtype=torch.int32)
    lengths = torch.full((2,), 8, dtype=torch.int32)
    impl._global_topk = lambda *args, **kwargs: (indices, lengths)
    q = torch.empty(2, heads, 576, dtype=torch.bfloat16)
    kv = torch.empty(1, 64, 576, dtype=torch.int8)
    monkeypatch.setattr(
        quant_ops,
        "scaled_int8_quant_for_attn",
        lambda *args, **kwargs: (q.to(torch.int8), torch.ones(2, heads)),
    )
    result = torch.empty(2, heads, 512, dtype=q.dtype)

    def run(*args, **kwargs):
        if enabled and heads == 64:
            assert kwargs["topk_length"] is lengths
        else:
            assert "topk_length" not in kwargs
        assert kwargs["attn_sink"] is impl.attn_sink
        assert kwargs["output_dtype"] == torch.bfloat16
        return result

    monkeypatch.setattr(sparse_ops, "sparse_flash_attn_int8", run)
    assert impl._forward_int8_kv(q, kv, indices, None) is result


def test_empty_int8_queries_do_not_convert_or_launch():
    impl = HYV4FlashMLASparseImpl.__new__(HYV4FlashMLASparseImpl)
    impl.hyv4_kv_cache_scale = torch.ones(1, 64, 2)
    impl._global_topk = lambda *args, **kwargs: pytest.fail(
        "empty input must not convert indices"
    )
    q = torch.empty(0, 64, 576, dtype=torch.bfloat16)
    result = impl._forward_int8_kv(q, torch.empty(1, 64, 576), torch.empty(0, 8), None)
    assert result.shape == (0, 64, 512) and result.dtype == q.dtype


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("torch_ops", [False, True])
@torch.inference_mode()
def test_native_int8_prefill_chain(monkeypatch, torch_ops):
    from ixformer.core import config

    from vllm_iluvatar.ilu_util import arch

    if not arch.is_ivcore11():
        pytest.skip("MR fused Q quantizer")
    monkeypatch.setattr(config, "IXFORMER_USE_TORCH_OPS", torch_ops)
    torch.manual_seed(151)
    n, heads, topk, kv_tokens = 8, 64, 128, 513
    q = torch.randn(n, heads, 576, device="cuda", dtype=torch.bfloat16)
    kv = torch.randint(-100, 101, (kv_tokens, 1, 576), device="cuda", dtype=torch.int8)
    lengths = torch.tensor(
        [0, 1, 7, 63, 64, 65, 127, 128], device="cuda", dtype=torch.int32
    )
    indices = torch.randint(kv_tokens, (n, topk), device="cuda", dtype=torch.int32)
    indices.masked_fill_(
        torch.arange(topk, device="cuda")[None, :] >= lengths[:, None], -1
    )
    impl = HYV4FlashMLASparseImpl.__new__(HYV4FlashMLASparseImpl)
    impl.hyv4_kv_cache_scale = torch.rand(kv_tokens, 1, 2, device="cuda") * 0.01 + 0.005
    impl.softmax_scale = 576**-0.5
    impl.attn_sink = torch.linspace(-3, 10, heads, device="cuda")
    # Only scheduling metadata is supplied directly. Quantization, native
    # bindings and the ixinfer V3 call all use the installed production APIs.
    impl._global_topk = lambda *args, **kwargs: (indices, lengths)
    monkeypatch.setenv("VLLM_ILU_HYV4_INT8_MLA_VALID_PREFIX", "0")
    expected = impl._forward_int8_kv(q, kv, indices, None)
    monkeypatch.setenv("VLLM_ILU_HYV4_INT8_MLA_VALID_PREFIX", "1")
    actual = impl._forward_int8_kv((q[..., :512], q[..., 512:]), kv, indices, None)
    torch.testing.assert_close(actual, expected, atol=0.001, rtol=0.01)
