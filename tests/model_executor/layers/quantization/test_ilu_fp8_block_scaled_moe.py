# SPDX-License-Identifier: Apache-2.0
"""Unit tests for native 128x128 block-scaled FP8 MoE (3D-batched CUDA-graph path)."""

from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch
import torch.nn as nn
from vllm.model_executor.layers.quantization.fp8 import Fp8Config

from tests.conftest import requires_corex30
from vllm_iluvatar.model_executor.layers.quantization.backends.fp8 import (
    block_scaled_moe as bsm,
)


class _DummyBlockFp8MoELayer(nn.Module):
    def __init__(
        self,
        *,
        num_local_experts: int = 4,
        num_global_experts: int = 16,
        hidden_size: int = 256,
        inter_size: int = 256,
        device: str = "cpu",
        with_map: bool = True,
        swiglu_limit: float | None = None,
        out_scale: float = 1.0,
    ) -> None:
        super().__init__()
        self.moe_config = None
        self.apply_router_weight_on_input = False
        self.swiglu_limit = swiglu_limit
        self._ilu_output_scale = out_scale

        def _make_bq(n: int, k: int) -> tuple[torch.Tensor, torch.Tensor]:
            w = (
                torch.randn(
                    num_local_experts, n, k, device=device, dtype=torch.bfloat16
                )
                * 0.05
            )
            wb = w.float().view(num_local_experts, n // 128, 128, k // 128, 128)
            amax = wb.abs().amax(dim=(2, 4), keepdim=True).clamp(min=1e-4)
            sf = amax / 448.0
            wq = (wb / sf).clamp(-448.0, 448.0).to(torch.float8_e4m3fn)
            return (
                wq.view(num_local_experts, n, k).contiguous(),
                sf.view(num_local_experts, n // 128, k // 128).contiguous(),
            )

        w13_q, w13_s = _make_bq(2 * inter_size, hidden_size)
        w2_q, w2_s = _make_bq(hidden_size, inter_size)
        self.w13_weight = nn.Parameter(w13_q, requires_grad=False)
        self.w13_weight_scale_inv = nn.Parameter(w13_s, requires_grad=False)
        self.w2_weight = nn.Parameter(w2_q, requires_grad=False)
        self.w2_weight_scale_inv = nn.Parameter(w2_s, requires_grad=False)

        if with_map:
            emap = torch.full(
                (num_global_experts,), -1, dtype=torch.int32, device=device
            )
            emap[4 : 4 + num_local_experts] = torch.arange(
                num_local_experts, dtype=torch.int32, device=device
            )
            self.expert_map = emap
        else:
            self.expert_map = None


def test_block_scaled_moe_rejects_non_128_block_size() -> None:
    layer = _DummyBlockFp8MoELayer()
    cfg = Fp8Config(is_checkpoint_fp8_serialized=True, weight_block_size=[64, 64])
    with pytest.raises(ValueError, match="weight_block_size"):
        bsm.IluFp8BlockScaledMoEMethod(cfg, layer)


@pytest.mark.parametrize("e8m0", ["0", "1"])
def test_block_scaled_moe_process_weights_transposes_scales(
    monkeypatch: pytest.MonkeyPatch, e8m0: str
) -> None:
    monkeypatch.setenv("VLLM_ILU_FP8_E8M0", e8m0)
    layer = _DummyBlockFp8MoELayer(
        num_local_experts=4, hidden_size=512, inter_size=256, device="cpu"
    )
    cfg = Fp8Config(is_checkpoint_fp8_serialized=True, weight_block_size=[128, 128])
    method = bsm.IluFp8BlockScaledMoEMethod(cfg, layer)
    method.process_weights_after_loading(layer)

    assert tuple(layer.w13_weight_scale_inv.shape) == (4, 4, 4)
    assert tuple(layer.w2_weight_scale_inv.shape) == (4, 2, 4)
    assert layer.w13_weight_scale_inv.is_contiguous()
    assert layer.w2_weight_scale_inv.is_contiguous()
    if e8m0 == "1":
        log2_s = torch.log2(layer.w13_weight_scale_inv)
        assert torch.allclose(log2_s, torch.round(log2_s))


@pytest.mark.parametrize("fp32_red", ["0", "1"])
def test_block_scaled_moe_empty_tokens(
    monkeypatch: pytest.MonkeyPatch, fp32_red: str
) -> None:
    monkeypatch.setenv("VLLM_ILU_TP16_FP32_REDUCE", fp32_red)
    layer = _DummyBlockFp8MoELayer(device="cpu")
    cfg = Fp8Config(is_checkpoint_fp8_serialized=True, weight_block_size=[128, 128])
    method = bsm.IluFp8BlockScaledMoEMethod(cfg, layer)

    x = torch.empty((0, 256), dtype=torch.bfloat16)
    topk_w = torch.empty((0, 4), dtype=torch.float32)
    topk_ids = torch.empty((0, 4), dtype=torch.int32)
    out = method.apply(layer, x, topk_w, topk_ids)
    expected_dtype = torch.float32 if fp32_red == "1" else torch.bfloat16
    assert out.shape == (0, 256)
    assert out.dtype == expected_dtype

    # Empty tokens with mismatched shared_experts_input dtype casts to ret_dtype.
    sh_in = torch.empty(
        (0, 256), dtype=torch.float32 if fp32_red == "0" else torch.bfloat16
    )
    out_sh = method.apply(
        layer, x, topk_w, topk_ids, shared_experts=object(), shared_experts_input=sh_in
    )
    assert out_sh.dtype == expected_dtype


def test_block_scaled_moe_rejects_bias_and_unsupported_activation() -> None:
    cfg = Fp8Config(is_checkpoint_fp8_serialized=True, weight_block_size=[128, 128])
    layer = _DummyBlockFp8MoELayer(device="cpu")
    layer.moe_config = SimpleNamespace(
        has_bias=True, is_act_and_mul=True, activation="silu"
    )
    with pytest.raises(NotImplementedError, match="bias"):
        bsm.IluFp8BlockScaledMoEMethod(cfg, layer)

    layer.moe_config = SimpleNamespace(
        has_bias=False, is_act_and_mul=True, activation="swigluoai_uninterleave"
    )
    with pytest.raises(NotImplementedError, match="activation"):
        bsm.IluFp8BlockScaledMoEMethod(cfg, layer)

    # SwiGLUStep defaults clamp limit to 7.0 when swiglu_limit is None.
    layer.moe_config = SimpleNamespace(
        has_bias=False, is_act_and_mul=True, activation="swiglustep"
    )
    layer.swiglu_limit = None
    method = bsm.IluFp8BlockScaledMoEMethod(cfg, layer)
    assert method._resolve_clamp_limit(layer) == 7.0


def test_block_scaled_moe_ignores_negative_padding_topk_ids(monkeypatch) -> None:
    monkeypatch.setenv("VLLM_ILU_TP16_FP32_REDUCE", "0")
    layer = _DummyBlockFp8MoELayer(
        num_local_experts=4,
        num_global_experts=16,
        hidden_size=256,
        inter_size=128,
        device="cpu",
        with_map=True,
    )
    # Map last global expert (index 15) to local expert 0 so a buggy expert_map[-1]
    # lookup would route gid == -1 to local expert 0 and yield non-zero output.
    layer.expert_map[-1] = 0
    cfg = Fp8Config(is_checkpoint_fp8_serialized=True, weight_block_size=[128, 128])
    method = bsm.IluFp8BlockScaledMoEMethod(cfg, layer)
    method.process_weights_after_loading(layer)

    from vllm_iluvatar.model_executor.kernels.linear.scaled_mm import (
        ilu_fp8_block_scaled_mm as fp8_mm,
    )

    def _ref_linear(a, w, bs_kn, *, out_dtype):
        return fp8_mm.fp8_block_scaled_linear_fp32(a, w, bs_kn, use_ue8m0=False).to(
            out_dtype
        )

    monkeypatch.setattr(bsm, "fp8_block_scaled_linear", _ref_linear)
    x = torch.randn(3, 256, dtype=torch.bfloat16)
    topk_w = torch.ones((3, 2), dtype=torch.float32)
    topk_ids = torch.full((3, 2), -1, dtype=torch.int32)
    out = method.apply(layer, x, topk_w, topk_ids)
    assert torch.equal(out, torch.zeros_like(x))


@requires_corex30
@pytest.mark.parametrize("e8m0", ["0", "1"])
@pytest.mark.parametrize("fp32_red", ["0", "1"])
def test_block_scaled_moe_3d_batched_parity(
    monkeypatch: pytest.MonkeyPatch, e8m0: str, fp32_red: str
) -> None:
    monkeypatch.setenv("VLLM_ILU_FP8_E8M0", e8m0)
    monkeypatch.setenv("VLLM_ILU_FP8_ACT_UE8M0", e8m0)
    monkeypatch.setenv("VLLM_ILU_TP16_FP32_REDUCE", fp32_red)
    torch.manual_seed(123)
    layer = _DummyBlockFp8MoELayer(
        num_local_experts=8,
        num_global_experts=32,
        hidden_size=512,
        inter_size=256,
        device="cuda",
        with_map=True,
        swiglu_limit=7.0,
        out_scale=0.5,
    )
    cfg = Fp8Config(is_checkpoint_fp8_serialized=True, weight_block_size=[128, 128])
    method = bsm.IluFp8BlockScaledMoEMethod(cfg, layer)
    method.process_weights_after_loading(layer)

    for num_tokens in (1, 2, 10, 32):
        x = torch.randn(num_tokens, 512, device="cuda", dtype=torch.bfloat16) * 0.5
        probs = torch.rand(num_tokens, 32, device="cuda")
        probs[:, 4:12] *= 3.0
        if num_tokens >= 2:
            probs[0, 4:12] = 0.0
        vals, ids = torch.topk(probs, k=4, dim=-1)
        weights = (vals / vals.sum(dim=-1, keepdim=True)).to(torch.float32)
        ids = ids.to(torch.int32)
        sh = (
            torch.randn(
                num_tokens,
                512,
                device="cuda",
                dtype=torch.float32 if fp32_red == "1" else torch.bfloat16,
            )
            * 0.2
        )

        monkeypatch.setattr(bsm, "_BATCHED_GRAPH_MAX_TOKENS", -1)
        y_ref = method.apply(
            layer, x, weights, ids, shared_experts=object(), shared_experts_input=sh
        )
        monkeypatch.setattr(bsm, "_BATCHED_GRAPH_MAX_TOKENS", 256)
        y_new = method.apply(
            layer, x, weights, ids, shared_experts=object(), shared_experts_input=sh
        )

        assert y_new.shape == y_ref.shape
        assert y_new.dtype == y_ref.dtype
        max_abs = float((y_ref.float() - y_new.float()).abs().max().item())
        tol = 1e-4 if (e8m0 == "1" and fp32_red == "1") else 5e-3
        assert max_abs <= tol, (
            f"T={num_tokens} e8m0={e8m0} fp32={fp32_red} max_abs={max_abs}"
        )


@requires_corex30
def test_block_scaled_moe_3d_batched_cudagraph(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("VLLM_ILU_FP8_E8M0", "1")
    monkeypatch.setenv("VLLM_ILU_FP8_ACT_UE8M0", "1")
    monkeypatch.setenv("VLLM_ILU_TP16_FP32_REDUCE", "0")
    torch.manual_seed(7)
    layer = _DummyBlockFp8MoELayer(
        num_local_experts=8,
        num_global_experts=32,
        hidden_size=512,
        inter_size=256,
        device="cuda",
        with_map=True,
    )
    cfg = Fp8Config(is_checkpoint_fp8_serialized=True, weight_block_size=[128, 128])
    method = bsm.IluFp8BlockScaledMoEMethod(cfg, layer)
    method.process_weights_after_loading(layer)

    x = torch.randn(10, 512, device="cuda", dtype=torch.bfloat16) * 0.5
    probs = torch.rand(10, 32, device="cuda")
    probs[:, 4:12] *= 3.0
    vals, ids = torch.topk(probs, k=4, dim=-1)
    weights = (vals / vals.sum(dim=-1, keepdim=True)).to(torch.float32)
    ids = ids.to(torch.int32)
    sh = torch.randn(10, 512, device="cuda", dtype=torch.bfloat16) * 0.2
    sh_mod = object()

    for _ in range(3):
        method.apply(
            layer, x, weights, ids, shared_experts=sh_mod, shared_experts_input=sh
        )
    torch.cuda.synchronize()

    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        y_graph = method.apply(
            layer, x, weights, ids, shared_experts=sh_mod, shared_experts_input=sh
        )
    torch.cuda.synchronize()

    x.copy_(torch.randn_like(x) * 0.5)
    sh.copy_(torch.randn_like(sh) * 0.2)
    y_eager = method.apply(
        layer, x, weights, ids, shared_experts=sh_mod, shared_experts_input=sh
    )
    graph.replay()
    torch.cuda.synchronize()

    assert torch.equal(y_graph, y_eager)


def test_block_scaled_moe_accepts_real_moe_activation_enum() -> None:
    from vllm.model_executor.layers.fused_moe.activation import MoEActivation

    cfg = Fp8Config(is_checkpoint_fp8_serialized=True, weight_block_size=[128, 128])
    for act, expected in (
        (MoEActivation.SILU, "silu"),
        (MoEActivation.SWIGLUSTEP, "swiglustep"),
    ):
        layer = _DummyBlockFp8MoELayer()
        layer.activation = act
        layer.moe_config = SimpleNamespace(
            has_bias=False, is_act_and_mul=True, activation=act
        )
        method = bsm.IluFp8BlockScaledMoEMethod(cfg, layer)
        assert method.activation == expected

    bad_layer = _DummyBlockFp8MoELayer()
    bad_layer.activation = MoEActivation.GELU
    bad_layer.moe_config = SimpleNamespace(
        has_bias=False, is_act_and_mul=True, activation=MoEActivation.GELU
    )
    with pytest.raises(NotImplementedError, match="silu/swiglustep"):
        bsm.IluFp8BlockScaledMoEMethod(cfg, bad_layer)


def test_block_scaled_moe_swiglustep_independent_fp32_reference(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify clamp(silu(gate), max=limit) * clamp(up, -limit, limit) contract."""
    import torch.nn.functional as F
    from vllm.model_executor.layers.fused_moe.activation import MoEActivation

    monkeypatch.setenv("VLLM_ILU_TP16_FP32_REDUCE", "1")
    layer = _DummyBlockFp8MoELayer(
        num_local_experts=1,
        num_global_experts=1,
        hidden_size=128,
        inter_size=128,
        device="cpu",
        with_map=False,
        swiglu_limit=1.0,
    )
    layer.activation = MoEActivation.SWIGLUSTEP
    cfg = Fp8Config(is_checkpoint_fp8_serialized=True, weight_block_size=[128, 128])
    method = bsm.IluFp8BlockScaledMoEMethod(cfg, layer)
    method.process_weights_after_loading(layer)

    # First linear returns gate=10.0, up=1.0 (contract: clamp(silu(10), max=1) * 1 = 1.0,
    # whereas buggy silu(clamp(10, max=1)) * 1 would give silu(1) ~= 0.7311).
    call_idx = {"n": 0}

    def _controlled_linear(a, w, bs_kn, *, out_dtype):
        call_idx["n"] += 1
        if call_idx["n"] == 1:
            gate = torch.full((a.shape[0], 128), 10.0, dtype=out_dtype)
            up = torch.full((a.shape[0], 128), 1.0, dtype=out_dtype)
            return torch.cat([gate, up], dim=-1)
        return a.to(out_dtype)

    monkeypatch.setattr(bsm, "fp8_block_scaled_linear", _controlled_linear)
    x = torch.ones((2, 128), dtype=torch.bfloat16)
    topk_w = torch.ones((2, 1), dtype=torch.float32)
    topk_ids = torch.zeros((2, 1), dtype=torch.int32)
    out = method.apply(layer, x, topk_w, topk_ids)

    expected_gate = F.silu(torch.tensor(10.0)).clamp(max=1.0)
    expected = torch.full((2, 128), float(expected_gate * 1.0), dtype=torch.float32)
    assert torch.allclose(out, expected, atol=1e-2, rtol=1e-2)


def test_block_scaled_moe_oob_and_empty_expert_map(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Eager path safely ignores OOB/negative topk_ids and empty expert_map."""
    cfg = Fp8Config(is_checkpoint_fp8_serialized=True, weight_block_size=[128, 128])
    for emap in (
        None,
        torch.empty((0,), dtype=torch.int32),
    ):
        layer = _DummyBlockFp8MoELayer(
            num_local_experts=2,
            num_global_experts=8,
            hidden_size=128,
            inter_size=128,
            device="cpu",
            with_map=False,
        )
        layer.expert_map = emap
        method = bsm.IluFp8BlockScaledMoEMethod(cfg, layer)
        method.process_weights_after_loading(layer)
        x = torch.randn((3, 128), dtype=torch.bfloat16)
        topk_w = torch.ones((3, 2), dtype=torch.float32)
        topk_ids = torch.tensor([[-1, 99], [2, -5], [100, 3]], dtype=torch.int32)
        out = method.apply(layer, x, topk_w, topk_ids)
        assert torch.equal(out, torch.zeros_like(x))


def test_block_scaled_moe_max_batched_graph_tokens_bounds() -> None:
    assert bsm.max_batched_graph_tokens(16) == 256
    assert bsm.max_batched_graph_tokens(64) == 256
    assert bsm.max_batched_graph_tokens(256) == 64


@requires_corex30
def test_block_scaled_moe_swiglustep_triton_independent_fp32_ref(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify GPU 3D Triton swiglustep matches independent FP32 contract (not just eager self-parity)."""
    import torch.nn.functional as F
    from vllm.model_executor.layers.fused_moe.activation import MoEActivation

    monkeypatch.setenv("VLLM_ILU_FP8_E8M0", "0")
    monkeypatch.setenv("VLLM_ILU_FP8_ACT_UE8M0", "0")
    monkeypatch.setenv("VLLM_ILU_TP16_FP32_REDUCE", "1")
    torch.manual_seed(99)
    layer = _DummyBlockFp8MoELayer(
        num_local_experts=2,
        num_global_experts=4,
        hidden_size=256,
        inter_size=128,
        device="cuda",
        with_map=False,
        swiglu_limit=1.0,
    )
    layer.activation = MoEActivation.SWIGLUSTEP
    cfg = Fp8Config(is_checkpoint_fp8_serialized=True, weight_block_size=[128, 128])
    method = bsm.IluFp8BlockScaledMoEMethod(cfg, layer)

    # Deterministic positive weights so gate >> limit=1.0 and up >= 1.0:
    # contract clamp(silu(gate), max=1) * clamp(up, -1, 1) == 1.0,
    # whereas buggy silu(clamp(gate, max=1)) * clamp(up, -1, 1) ~= 0.731 (>25% error).
    layer.w13_weight.data.fill_(1.0)
    layer.w13_weight_scale_inv.data.fill_(0.0625)
    layer.w2_weight.data.fill_(1.0)
    layer.w2_weight_scale_inv.data.fill_(0.0625)
    w13_fp32 = torch.full((2, 256, 256), 0.0625, device="cuda", dtype=torch.float32)
    w2_fp32 = torch.full((2, 256, 128), 0.0625, device="cuda", dtype=torch.float32)
    method.process_weights_after_loading(layer)

    x = torch.ones((4, 256), device="cuda", dtype=torch.bfloat16)
    topk_w = torch.tensor([[0.6, 0.4]] * 4, device="cuda", dtype=torch.float32)
    topk_ids = torch.tensor(
        [[0, 1], [1, 0], [-1, 0], [1, 99]], device="cuda", dtype=torch.int32
    )

    y_3d = method.apply(layer, x, topk_w, topk_ids)

    # Independent pure-PyTorch FP32 reference (and wrong-order baseline check).
    ref = torch.zeros((4, 256), device="cuda", dtype=torch.float32)
    wrong_ref = torch.zeros((4, 256), device="cuda", dtype=torch.float32)
    for t in range(4):
        for k in range(2):
            e = int(topk_ids[t, k].item())
            if 0 <= e < 2:
                h13 = x[t : t + 1].float() @ w13_fp32[e].T
                g, u = h13.chunk(2, dim=-1)
                act = F.silu(g).clamp(max=1.0) * u.clamp(min=-1.0, max=1.0)
                wrong_act = F.silu(g.clamp(max=1.0)) * u.clamp(min=-1.0, max=1.0)
                ref[t] += topk_w[t, k] * (act @ w2_fp32[e].T).squeeze(0)
                wrong_ref[t] += topk_w[t, k] * (wrong_act @ w2_fp32[e].T).squeeze(0)

    rel_err = (y_3d - ref).norm() / ref.norm().clamp(min=1e-6)
    wrong_err = (y_3d - wrong_ref).norm() / wrong_ref.norm().clamp(min=1e-6)
    assert rel_err.item() < 0.02, f"3D Triton swiglustep rel_err={rel_err.item():.4f}"
    assert wrong_err.item() > 0.20, (
        f"expected >20% gap vs buggy clamp order, got {wrong_err.item():.4f}"
    )


def test_block_scaled_moe_silu_swiglu_limit_clamp_before_silu_ref(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify activation='silu' + swiglu_limit matches swiglu_clamp (clamp BEFORE silu)."""
    import torch.nn.functional as F
    from vllm.model_executor.layers.fused_moe.activation import MoEActivation

    monkeypatch.setenv("VLLM_ILU_TP16_FP32_REDUCE", "1")
    layer = _DummyBlockFp8MoELayer(
        num_local_experts=1,
        num_global_experts=1,
        hidden_size=128,
        inter_size=128,
        device="cpu",
        with_map=False,
        swiglu_limit=1.0,
    )
    layer.activation = MoEActivation.SILU
    cfg = Fp8Config(is_checkpoint_fp8_serialized=True, weight_block_size=[128, 128])
    method = bsm.IluFp8BlockScaledMoEMethod(cfg, layer)
    method.process_weights_after_loading(layer)

    # First linear returns gate=10.0, up=1.0:
    # swiglu_clamp contract: silu(clamp(10, max=1)) * 1 = silu(1) ~= 0.7311,
    # whereas swiglustep clamp-after-silu would return 1.0.
    call_idx = {"n": 0}

    def _controlled_linear(a, w, bs_kn, *, out_dtype):
        call_idx["n"] += 1
        if call_idx["n"] == 1:
            gate = torch.full((a.shape[0], 128), 10.0, dtype=out_dtype)
            up = torch.full((a.shape[0], 128), 1.0, dtype=out_dtype)
            return torch.cat([gate, up], dim=-1)
        return a.to(out_dtype)

    monkeypatch.setattr(bsm, "fp8_block_scaled_linear", _controlled_linear)
    x = torch.ones((2, 128), dtype=torch.bfloat16)
    topk_w = torch.ones((2, 1), dtype=torch.float32)
    topk_ids = torch.zeros((2, 1), dtype=torch.int32)
    out = method.apply(layer, x, topk_w, topk_ids)

    expected_gate = F.silu(torch.tensor(10.0).clamp(max=1.0))
    expected = torch.full((2, 128), float(expected_gate * 1.0), dtype=torch.float32)
    assert torch.allclose(out, expected, atol=1e-2, rtol=1e-2)

    # Invalid swiglu_limit values must be rejected for activation='silu'.
    for bad_lim in (0.0, -1.0, float("nan"), float("inf")):
        layer.swiglu_limit = bad_lim
        with pytest.raises(ValueError, match="finite and positive"):
            method._resolve_clamp_limit(layer)


@requires_corex30
def test_block_scaled_moe_silu_swiglu_limit_triton_independent_fp32_ref(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify GPU 3D Triton silu+swiglu_limit matches swiglu_clamp (clamp BEFORE silu)."""
    import torch.nn.functional as F
    from vllm.model_executor.layers.fused_moe.activation import MoEActivation

    monkeypatch.setenv("VLLM_ILU_FP8_E8M0", "0")
    monkeypatch.setenv("VLLM_ILU_FP8_ACT_UE8M0", "0")
    monkeypatch.setenv("VLLM_ILU_TP16_FP32_REDUCE", "1")
    torch.manual_seed(99)
    layer = _DummyBlockFp8MoELayer(
        num_local_experts=2,
        num_global_experts=4,
        hidden_size=256,
        inter_size=128,
        device="cuda",
        with_map=False,
        swiglu_limit=1.0,
    )
    layer.activation = MoEActivation.SILU
    cfg = Fp8Config(is_checkpoint_fp8_serialized=True, weight_block_size=[128, 128])
    method = bsm.IluFp8BlockScaledMoEMethod(cfg, layer)

    layer.w13_weight.data.fill_(1.0)
    layer.w13_weight_scale_inv.data.fill_(0.0625)
    layer.w2_weight.data.fill_(1.0)
    layer.w2_weight_scale_inv.data.fill_(0.0625)
    w13_fp32 = torch.full((2, 256, 256), 0.0625, device="cuda", dtype=torch.float32)
    w2_fp32 = torch.full((2, 256, 128), 0.0625, device="cuda", dtype=torch.float32)
    method.process_weights_after_loading(layer)

    x = torch.ones((4, 256), device="cuda", dtype=torch.bfloat16)
    topk_w = torch.tensor([[0.6, 0.4]] * 4, device="cuda", dtype=torch.float32)
    topk_ids = torch.tensor(
        [[0, 1], [1, 0], [-1, 0], [1, 99]], device="cuda", dtype=torch.int32
    )

    y_3d = method.apply(layer, x, topk_w, topk_ids)

    ref = torch.zeros((4, 256), device="cuda", dtype=torch.float32)
    wrong_ref = torch.zeros((4, 256), device="cuda", dtype=torch.float32)
    for t in range(4):
        for k in range(2):
            e = int(topk_ids[t, k].item())
            if 0 <= e < 2:
                h13 = x[t : t + 1].float() @ w13_fp32[e].T
                g, u = h13.chunk(2, dim=-1)
                act = F.silu(g.clamp(max=1.0)) * u.clamp(min=-1.0, max=1.0)
                wrong_act = F.silu(g).clamp(max=1.0) * u.clamp(min=-1.0, max=1.0)
                ref[t] += topk_w[t, k] * (act @ w2_fp32[e].T).squeeze(0)
                wrong_ref[t] += topk_w[t, k] * (wrong_act @ w2_fp32[e].T).squeeze(0)

    rel_err = (y_3d - ref).norm() / ref.norm().clamp(min=1e-6)
    wrong_err = (y_3d - wrong_ref).norm() / wrong_ref.norm().clamp(min=1e-6)
    assert rel_err.item() < 0.02, f"3D Triton swiglu_clamp rel_err={rel_err.item():.4f}"
    assert wrong_err.item() > 0.20, (
        f"expected >20% gap vs clamp-after-silu order, got {wrong_err.item():.4f}"
    )


def test_block_scaled_moe_capture_guard_single_token_dtype_and_input_weight(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """T=1 capture with FP16 or apply_router_weight_on_input=True raises clear eager-only hint."""

    class _FakeCudaTensor(torch.Tensor):
        @property
        def is_cuda(self) -> bool:
            return True

    cfg = Fp8Config(is_checkpoint_fp8_serialized=True, weight_block_size=[128, 128])
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: True)

    # Case 1: T=1, float16 -> must recommend eager mode, not lowering capture size.
    layer_fp16 = _DummyBlockFp8MoELayer(
        num_local_experts=2,
        num_global_experts=2,
        hidden_size=128,
        inter_size=128,
        device="cpu",
        with_map=False,
    )
    method_fp16 = bsm.IluFp8BlockScaledMoEMethod(cfg, layer_fp16)
    method_fp16.process_weights_after_loading(layer_fp16)
    x_fp16 = torch.ones((1, 128), dtype=torch.float16).as_subclass(_FakeCudaTensor)
    topk_w = torch.ones((1, 1), dtype=torch.float32)
    topk_ids = torch.zeros((1, 1), dtype=torch.int32)
    with pytest.raises(RuntimeError, match="Use eager mode") as exc_fp16:
        method_fp16.apply(layer_fp16, x_fp16, topk_w, topk_ids)
    assert "dtype=torch.float16" in str(exc_fp16.value)
    assert "Lower max_cudagraph_capture_size" not in str(exc_fp16.value)

    # Case 2: T=1, bfloat16 + apply_router_weight_on_input=True -> eager-only hint.
    layer_inw = _DummyBlockFp8MoELayer(
        num_local_experts=2,
        num_global_experts=2,
        hidden_size=128,
        inter_size=128,
        device="cpu",
        with_map=False,
    )
    layer_inw.apply_router_weight_on_input = True
    method_inw = bsm.IluFp8BlockScaledMoEMethod(cfg, layer_inw)
    method_inw.process_weights_after_loading(layer_inw)
    x_bf16 = torch.ones((1, 128), dtype=torch.bfloat16).as_subclass(_FakeCudaTensor)
    with pytest.raises(RuntimeError, match="Use eager mode") as exc_inw:
        method_inw.apply(layer_inw, x_bf16, topk_w, topk_ids)
    assert "apply_weight_on_input=True" in str(exc_inw.value)
    assert "Lower max_cudagraph_capture_size" not in str(exc_inw.value)

    # Control: T > graph_max_tokens with bfloat16 & output weighting -> suggests lowering size.
    monkeypatch.setattr(bsm, "max_batched_graph_tokens", lambda n: 2)
    layer_inw.apply_router_weight_on_input = False
    x_big = torch.ones((4, 128), dtype=torch.bfloat16).as_subclass(_FakeCudaTensor)
    with pytest.raises(RuntimeError, match="Lower max_cudagraph_capture_size"):
        method_inw.apply(
            layer_inw,
            x_big,
            torch.ones((4, 1), dtype=torch.float32),
            torch.zeros((4, 1), dtype=torch.int32),
        )
