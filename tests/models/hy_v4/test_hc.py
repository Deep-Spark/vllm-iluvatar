# SPDX-License-Identifier: Apache-2.0
"""BI iHC dispatch, FP32 projection preservation, numerics and graph replay."""

import sys
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch
from torch import nn

from tests.conftest import requires_cuda
from vllm_iluvatar.ilu_util import arch
from vllm_iluvatar.models.hy_v4 import hc


class _Projection(nn.Linear):
    def __init__(self, input_size, output_size, params_dtype, bias, prefix):
        super().__init__(input_size, output_size, bias=bias, dtype=params_dtype)
        nn.init.normal_(self.weight, std=6e-3)

    def forward(self, x):
        return super().forward(x), None


def _config(monkeypatch, hidden):
    monkeypatch.setattr(hc, "ReplicatedLinear", _Projection)
    return SimpleNamespace(
        enable_ihc=True,
        rms_norm_eps=1e-5,
        hc_eps=1e-6,
        hc_mult=4,
        hidden_size=hidden,
        hc_magnitude=2.0,
    )


def _layers(monkeypatch, hidden):
    config = _config(monkeypatch, hidden)
    return (
        hc.HYV4HCPreLayer(config, hidden).cuda(),
        hc.HYV4HCPostLayer(config).cuda(),
        hc.HYV4HCHeadLayer(config, hidden).cuda(),
    )


@pytest.mark.parametrize("cuda_arch", ["ivcore11", "ivcore30", None])
def test_arch_dispatch_and_disable(monkeypatch, cuda_arch):
    monkeypatch.setattr(arch, "cuda_arch", lambda: cuda_arch)
    monkeypatch.delenv("VLLM_ILU_HYV4_FUSE_IHC", raising=False)
    assert (hc._ihc_ops() is not None) == (cuda_arch is not None)
    monkeypatch.setenv("VLLM_ILU_HYV4_FUSE_IHC", "0")
    assert hc._ihc_ops() is None


def test_bi_projection_keeps_original_fp32_storage(monkeypatch):
    monkeypatch.setattr(arch, "cuda_arch", lambda: "ivcore11")
    weight = torch.randn(8, 16, dtype=torch.float32)
    assert hc._native_projection(nn.Module(), weight) is weight
    monkeypatch.setattr(arch, "cuda_arch", lambda: "ivcore30")
    assert hc._native_projection(nn.Module(), weight).dtype == torch.bfloat16


@pytest.mark.parametrize(
    "hc_mult,hidden_dim",
    [(2, 4096), (4, 2048)],
)
def test_non_native_model_config_warns_once(monkeypatch, hc_mult, hidden_dim):
    warning_once = Mock()
    monkeypatch.setattr(hc.logger, "warning_once", warning_once)
    residual = torch.empty(1, hc_mult, hidden_dim, dtype=torch.bfloat16)

    assert not hc._native_shape(residual, hc_mult=hc_mult, hidden_dim=hidden_dim)
    warning_once.assert_called_once()
    assert "model config" in warning_once.call_args.args[0]


@requires_cuda
@pytest.mark.parametrize("hidden", [3072, 4096, 6144])
@pytest.mark.parametrize("tokens", [1, 4, 64, 65, 256])
@torch.inference_mode()
def test_bi_ihc_matches_eager(monkeypatch, hidden, tokens):
    if not arch.is_ivcore11():
        pytest.skip("BI dispatch boundary test")
    monkeypatch.setenv("VLLM_ILU_HYV4_PREFILL_IHC", "0")
    torch.manual_seed(17)
    pre, post, head = _layers(monkeypatch, hidden)
    # Exercise nontrivial gates and FP32 weights, not just initialized biases.
    pre.hc_scale.copy_(torch.tensor([0.25, 0.5], device="cuda"))
    head.hc_head_scale.fill_(0.25)
    residual = torch.randn(tokens, 4, hidden, dtype=torch.bfloat16, device="cuda")
    x = torch.randn(tokens, hidden, dtype=torch.bfloat16, device="cuda")

    monkeypatch.setenv("VLLM_ILU_HYV4_FUSE_IHC", "0")
    y_ref, gates_ref = pre(residual)
    post_ref = post(x, residual, gates_ref)
    head_ref = head(residual)
    monkeypatch.setenv("VLLM_ILU_HYV4_FUSE_IHC", "1")
    assert hc._native_projection_shape(
        residual, hc_mult=pre.hc_mult, hidden_dim=pre.hidden_dim
    ) == (tokens <= 64)
    y, gates = pre(residual)
    torch.testing.assert_close(y, y_ref, atol=2e-2, rtol=1e-2)
    torch.testing.assert_close(gates, gates_ref, atol=2e-6, rtol=1e-5)
    torch.testing.assert_close(
        post(x, residual, gates_ref), post_ref, atol=2e-2, rtol=1e-2
    )
    torch.testing.assert_close(head(residual), head_ref, atol=2e-2, rtol=1e-2)
    # The large-batch projection must retain the exact eager path.
    if tokens > 64:
        assert torch.equal(y, y_ref)
        assert torch.equal(gates, gates_ref)
        assert torch.equal(head(residual), head_ref)


@requires_cuda
@torch.inference_mode()
def test_bi_ihc_graph_replay_and_unsupported_inputs(monkeypatch):
    if not arch.is_ivcore11():
        pytest.skip("BI graph test")
    monkeypatch.setenv("VLLM_ILU_HYV4_FUSE_IHC", "1")
    pre, post, head = _layers(monkeypatch, 6144)
    residual = torch.randn(1, 4, 6144, dtype=torch.bfloat16, device="cuda")
    x = torch.randn(1, 6144, dtype=torch.bfloat16, device="cuda")

    def run():
        y, gates = pre(residual)
        return y, head(post(x, residual, gates))

    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        run()
    torch.cuda.current_stream().wait_stream(stream)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        actual = run()
    residual.normal_()
    x.normal_()
    graph.replay()
    for got, expected in zip(actual, run()):
        torch.testing.assert_close(got, expected, atol=0, rtol=0)
    native_shape = {
        "hc_mult": pre.hc_mult,
        "hidden_dim": pre.hidden_dim,
    }
    assert not hc._native_projection_shape(residual.float(), **native_shape)
    assert not hc._native_projection_shape(residual[:, :, ::2], **native_shape)
    assert not hc._native_projection_shape(
        residual[:, :, :1024].contiguous(), **native_shape
    )
    assert not hc._native_projection_shape(residual[:0], **native_shape)


@requires_cuda
@pytest.mark.parametrize("tokens", [1, 1024, 2048])
@torch.inference_mode()
def test_disabled_prefill_needs_no_split_package(monkeypatch, tokens):
    if not arch.is_ivcore11() and tokens > 1:
        pytest.skip("BI eager prefill fallback")
    monkeypatch.setenv("VLLM_ILU_HYV4_PREFILL_IHC", "0")
    monkeypatch.setenv("VLLM_ILU_HYV4_FUSE_IHC", "1")
    pre, _, _ = _layers(monkeypatch, 6144)
    x = torch.ones(tokens, 4, 6144, device="cuda", dtype=torch.bfloat16)
    for name in (
        "ixformer.inference.functions.models.hy4.ihc.float.ihc_split",
        "vllm_iluvatar.models.hy_v4.ihc_prefill",
    ):
        monkeypatch.setitem(sys.modules, name, None)
    actual = pre(x)
    assert actual[0].shape == (tokens, 6144)
    if tokens > 64:
        monkeypatch.setenv("VLLM_ILU_HYV4_FUSE_IHC", "0")
        torch.testing.assert_close(actual, pre(x), atol=0, rtol=0)


@requires_cuda
@pytest.mark.parametrize(
    "tokens,hidden", [(64, 6144), (65, 6144), (2048, 6144), (65, 3072)]
)
@torch.inference_mode()
def test_prefill_projection_retains_fp32_before_norm(monkeypatch, tokens, hidden):
    if not arch.is_ivcore11():
        pytest.skip("BI prefill precision")
    from ixformer.inference.functions.models.hy4.ihc.float.ihc import ref_fuse_ihc_head

    monkeypatch.setenv("VLLM_ILU_HYV4_PREFILL_IHC", "1")
    monkeypatch.setenv("VLLM_ILU_HYV4_FUSE_IHC", "1")
    config = _config(monkeypatch, hidden)
    layer = hc.HYV4HCLayer(config, 0).cuda()
    pre = layer.hc_pre
    head = hc.HYV4HCHeadLayer(config, hidden).cuda()
    # The first gate changes if the projection rounds 1 + 2**-9 to BF16.
    w = head.hc_head_fn.weight
    w.zero_()
    w[0, 0], w[0, 1] = 1 + 2**-9, -1
    head.hc_head_scale.fill_(512)
    head.hc_head_base.zero_()
    pre.hc_fn.weight.zero_()
    pre.hc_fn.weight[:4].copy_(w)
    pre.hc_scale.fill_(512)
    pre.hc_base.zero_()
    x = torch.ones(tokens, 4, hidden, device="cuda", dtype=torch.bfloat16)
    x[:, 0, hidden // 2 :] = -1
    norm = torch.ones(hidden, device="cuda", dtype=torch.bfloat16)
    args = (x, w, head.hc_head_scale, head.hc_head_base)
    expected = ref_fuse_ihc_head(*args)
    torch.testing.assert_close(head(x), expected, atol=0, rtol=0)
    torch.testing.assert_close(layer.pre(x)[0], expected, atol=0, rtol=0)
    assert layer.can_fuse_norm(x, norm) == (tokens <= 64)
    assert head.can_fuse_norm(x, norm) == (tokens <= 64)
    if head.can_fuse_norm(x, norm):
        actual = head(x, rms_weight=norm, rms_eps=1e-5)
    else:
        # Mirror the final PP stage: project in FP32, then apply RMSNorm.
        actual = torch.nn.functional.rms_norm(
            head(x).float(), (hidden,), norm.float(), eps=1e-5
        ).bfloat16()
        with pytest.raises(RuntimeError, match="fused rms_weight"):
            head(x, rms_weight=norm, rms_eps=1e-5)
        for name in ("rms_weight", "q_out", "scale_out"):
            with pytest.raises(RuntimeError, match="fused rms_weight"):
                layer.pre(x, **{name: norm})
    expected = ref_fuse_ihc_head(*args, rms_weight=norm, rms_eps=1e-5)
    torch.testing.assert_close(actual, expected, atol=0, rtol=0)


@torch.inference_mode()
def test_split_projection_cache_invalidation(monkeypatch):
    from vllm_iluvatar.models.hy_v4.ihc_prefill import _packed

    layer = hc.HYV4HCLayer(_config(monkeypatch, 16), 0)
    pre = layer.hc_pre
    weight = pre.hc_fn.weight
    assert not weight.is_inference()
    weight.zero_()
    cached = _packed(pre)
    assert cached is not None and _packed(pre) is cached
    weight.copy_(torch.ones_like(weight))
    assert torch.equal(_packed(pre)[:8], weight.bfloat16())
    # The checkpoint loader copies through .data, bypassing version tracking.
    layer.invalidate_projection_cache()
    weight.data.fill_(2)
    assert torch.equal(_packed(pre)[:8], weight.bfloat16())
    # A replacement parameter supplied by a loader may lack a version counter.
    pre.hc_fn.weight = nn.Parameter(torch.ones_like(weight), requires_grad=False)
    assert pre.hc_fn.weight.is_inference()
    _packed(pre)
    pre.hc_fn.weight.zero_()
    assert _packed(pre).count_nonzero() == 0


@requires_cuda
@torch.inference_mode()
def test_split_projection_after_inplace_reload(monkeypatch):
    if not arch.is_ivcore11():
        pytest.skip("BI split projection")
    monkeypatch.setenv("VLLM_ILU_HYV4_PREFILL_IHC", "1")
    monkeypatch.setenv("VLLM_ILU_HYV4_FUSE_IHC", "1")
    pre, _, _ = _layers(monkeypatch, 6144)
    pre.hc_fn.weight.zero_()
    pre.hc_scale.fill_(1)
    pre.hc_base.zero_()
    x = torch.ones(2048, 4, 6144, device="cuda", dtype=torch.bfloat16)
    before = pre(x)[0]
    pre.hc_fn.weight.copy_(torch.full_like(pre.hc_fn.weight, 1 / 24576))
    after = pre(x)[0]
    assert not torch.equal(before, after)
    monkeypatch.setenv("VLLM_ILU_HYV4_FUSE_IHC", "0")
    torch.testing.assert_close(after, pre(x)[0], atol=0, rtol=0)


@requires_cuda
@torch.inference_mode()
def test_prefill_fp32_opt_in_and_local_reuse(monkeypatch):
    if not arch.is_ivcore11():
        pytest.skip("BI prefill dispatch")
    config = _config(monkeypatch, 4096)
    left = hc.HYV4HCLayer(config, 0).cuda()
    right = hc.HYV4HCLayer(config, 0).cuda()
    residual = torch.randn(65, 4, 4096, device="cuda", dtype=torch.bfloat16)
    x = torch.randn(65, 4096, device="cuda", dtype=torch.bfloat16)
    post = torch.rand(65, 4, device="cuda")
    monkeypatch.setenv("VLLM_ILU_HYV4_FUSE_IHC", "1")
    monkeypatch.setenv("VLLM_ILU_HYV4_PREFILL_IHC", "0")
    assert not hc._native_projection_shape(residual, hc_mult=4, hidden_dim=4096)
    expected = left.post_then_pre(x, residual, post, right)
    monkeypatch.setenv("VLLM_ILU_HYV4_PREFILL_IHC", "1")
    assert hc._native_projection_shape(residual, hc_mult=4, hidden_dim=4096)
    actual = left.post_then_pre(x, residual, post, right)
    for a, e in zip(actual, expected):
        torch.testing.assert_close(a, e, atol=0.0078125, rtol=0.004)
    # No state is attached to the residual or retained between forwards.
    assert not hasattr(actual[-1], "_hy4_prepared")


@requires_cuda
@pytest.mark.parametrize(
    "tokens,hidden,offsets",
    [
        (64, 4096, (1, 0, 0)),
        (64, 6144, (2, 0, 0)),
        (64, 6144, (0, 4, 0)),
        (64, 6144, (0, 0, 2)),
        (65, 3072, (2, 0, 0)),
        (65, 4096, (1, 0, 0)),
        (65, 6144, (0, 1, 0)),
    ],
)
@torch.inference_mode()
def test_unaligned_output_falls_back(monkeypatch, tokens, hidden, offsets):
    monkeypatch.setattr(arch, "cuda_arch", lambda: "ivcore11")
    monkeypatch.setattr(hc, "_native_supports_3072", lambda device: True)
    config = _config(monkeypatch, hidden)
    left = hc.HYV4HCLayer(config, 0).cuda()
    right = hc.HYV4HCLayer(config, 0).cuda()

    def sliced(cols, offset, dtype):
        values = torch.randn(tokens * cols + offset, device="cuda", dtype=dtype)
        return values[offset:].view(tokens, cols)

    x = sliced(hidden, offsets[0], torch.bfloat16)
    residual = sliced(4 * hidden, offsets[1], torch.bfloat16).view(tokens, 4, hidden)
    gates = sliced(4, offsets[2], torch.float32)
    assert not hc._native_post_shape(x, residual, gates, hc_mult=4, hidden_dim=hidden)
    monkeypatch.setenv("VLLM_ILU_HYV4_FUSE_IHC", "0")
    expected_post = left.post(x, residual, gates)
    expected = left.post_then_pre(x, residual, gates, right)
    # Reject accidental entry into either native post path, independently of
    # whether the installed library happens to support unaligned accesses.
    unavailable = Mock(side_effect=AssertionError("unaligned native post"))
    monkeypatch.setattr(
        hc,
        "_ihc_ops",
        lambda: SimpleNamespace(
            fuse_ihc_post=unavailable, fuse_ihc_post_pre=unavailable
        ),
    )
    monkeypatch.setenv("VLLM_ILU_HYV4_PREFILL_IHC", "0")
    torch.testing.assert_close(
        left.post(x, residual, gates), expected_post, rtol=0, atol=0
    )
    monkeypatch.setenv("VLLM_ILU_HYV4_PREFILL_IHC", "1")
    # Keep the following pre stage on eager to isolate the boundary's fallback.
    monkeypatch.setattr(hc, "_native_projection_shape", lambda *args, **kwargs: False)
    actual = left.post_then_pre(x, residual, gates, right)
    for a, e in zip(actual, expected):
        torch.testing.assert_close(a, e, rtol=0, atol=0)
    unavailable.assert_not_called()


@requires_cuda
def test_mr_post_alignment_differs_from_cq(monkeypatch):
    residual = torch.empty(65, 4, 6144, device="cuda", dtype=torch.bfloat16)
    x = torch.empty(65 * 6144 + 2, device="cuda", dtype=torch.bfloat16)[2:].view(
        65, 6144
    )
    gates = torch.empty(65, 4, device="cuda", dtype=torch.float32)
    for arch_name, expected in (("ivcore11", True), ("ivcore30", False)):
        monkeypatch.setattr(arch, "cuda_arch", lambda name=arch_name: name)
        assert (
            hc._native_post_shape(x, residual, gates, hc_mult=4, hidden_dim=6144)
            is expected
        )


@requires_cuda
@pytest.mark.parametrize("enabled", [False, True])
@torch.inference_mode()
def test_decode_preserves_backend_selection(monkeypatch, enabled):
    monkeypatch.setattr(arch, "cuda_arch", lambda: "ivcore11")
    monkeypatch.setenv("VLLM_ILU_HYV4_PREFILL_IHC", str(int(enabled)))
    pre, post, head = _layers(monkeypatch, 4096)
    ops = Mock()
    monkeypatch.setattr(hc, "_ihc_ops", lambda: ops)
    residual = torch.zeros(1, 4, 4096, device="cuda", dtype=torch.bfloat16)
    pre(residual)
    post(residual[:, 0], residual, torch.ones(1, 4, device="cuda"))
    head(residual)
    for op in (ops.fuse_ihc_pre, ops.fuse_ihc_post, ops.fuse_ihc_head):
        op.assert_called_once()
        assert op.call_args.kwargs.get("backend") is None


@requires_cuda
@torch.inference_mode()
def test_flash_large_batch_keeps_its_fp32_projection(monkeypatch):
    from vllm_iluvatar.models.hy_v4 import ihc_fused

    monkeypatch.setattr(arch, "cuda_arch", lambda: "ivcore11")
    monkeypatch.setenv("VLLM_ILU_HYV4_PREFILL_IHC", "1")
    monkeypatch.setenv("VLLM_ILU_HYV4_FUSE_IHC", "1")
    config = _config(monkeypatch, 6144)
    layer = hc.HYV4HCLayer(config, 0, fused_fp32_projection=True).cuda()
    head = hc.HYV4HCHeadLayer(config, 6144, fused_fp32_projection=True).cuda()
    projection = Mock(return_value=(object(), object()))
    monkeypatch.setattr(ihc_fused, "fp32_ihc", projection)
    x = torch.empty(65, 4, 6144, device="cuda", dtype=torch.bfloat16)
    assert layer.hc_pre(x) is projection.return_value
    assert head(x) is projection.return_value[0]
    assert projection.call_count == 2
