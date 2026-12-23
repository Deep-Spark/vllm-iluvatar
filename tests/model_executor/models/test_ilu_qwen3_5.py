# SPDX-License-Identifier: Apache-2.0
"""Tests for the Iluvatar OOT Qwen3.5 dense and MoE models.

Covers:
  * OOT registration for both Qwen3.5 architectures.
  * The community attributes required by the attention-class replacement.
  * Numerical and operator checks for the two fused kernels used by
    ``Qwen3NextAttention._project_qkv_gate``.
"""

from __future__ import annotations

import ast
import importlib
import inspect
import textwrap

import pytest
import torch
import vllm_iluvatar._C  # noqa: F401
from conftest import requires_corex30, requires_cuda
from vllm.model_executor.layers.fused_qk_norm_rope import (
    fused_qk_rmsnorm_rope_gate as triton_fused_qk_rmsnorm_rope_gate,
)


def has_attr(cls: type, attr_name: str) -> bool:
    """Return whether ``cls.__init__`` directly assigns ``self.<attr_name>``."""
    source = textwrap.dedent(inspect.getsource(cls.__init__))
    tree = ast.parse(source)

    return any(
        isinstance(node, (ast.Assign, ast.AnnAssign))
        and any(
            isinstance(target, ast.Attribute)
            and isinstance(target.value, ast.Name)
            and target.value.id == "self"
            and target.attr == attr_name
            for target in (
                node.targets if isinstance(node, ast.Assign) else [node.target]
            )
        )
        for node in ast.walk(tree)
    )


def test_qwen3_5_oot_registration_points_at_plugin_subclasses():
    from vllm import ModelRegistry
    from vllm.model_executor.models.registry import _VLLM_MODELS

    from vllm_iluvatar.ilu_register import apply_oot_registrations

    architectures = (
        "Qwen3_5ForConditionalGeneration",
        "Qwen3_5MoeForConditionalGeneration",
    )

    # The plugin keeps the official architecture names, so both must already
    # exist in the community registry.
    for architecture in architectures:
        assert architecture in _VLLM_MODELS

    # Check the minimum community import dependencies used by the OOT module.
    try:
        qwen3_5 = importlib.import_module("vllm.model_executor.models.qwen3_5")
        qwen3_next = importlib.import_module("vllm.model_executor.models.qwen3_next")
    except ImportError as exc:
        raise AssertionError(
            "Failed to import Qwen3.5 community model dependencies"
        ) from exc

    assert hasattr(qwen3_5, "Qwen3_5ForConditionalGeneration")
    assert hasattr(qwen3_5, "Qwen3_5MoeForConditionalGeneration")
    assert hasattr(qwen3_next, "Qwen3NextAttention")

    # Statically check every community attribute consumed by the optimized
    # _project_qkv_gate implementation.
    attention = qwen3_next.Qwen3NextAttention
    for attr_name in (
        "attn_output_gate",
        "num_heads",
        "num_kv_heads",
        "head_dim",
        "q_size",
        "kv_size",
        "rotary_emb",
        "q_norm",
        "k_norm",
        "use_fused_qk_norm_rope_gate",
    ):
        assert has_attr(attention, attr_name), (
            f"Qwen3NextAttention.__init__ no longer defines self.{attr_name}"
        )

    # Apply OOT registration and verify both official entries resolve to the
    # Iluvatar subclasses.
    apply_oot_registrations()
    for architecture in architectures:
        entry = ModelRegistry.models[architecture]
        assert entry.module_name == "vllm_iluvatar.model_executor.models.qwen3_5"
        assert entry.class_name == architecture


def test_qwen3_5_plugin_classes_subclass_community():
    from vllm.model_executor.models.qwen3_5 import (
        Qwen3_5ForConditionalGeneration as _CommunityQwen3_5,
    )
    from vllm.model_executor.models.qwen3_5 import (
        Qwen3_5MoeForConditionalGeneration as _CommunityQwen3_5Moe,
    )
    from vllm.model_executor.models.qwen3_next import (
        Qwen3NextAttention as _CommunityQwen3NextAttention,
    )

    from vllm_iluvatar.model_executor.models.qwen3_5 import (
        Qwen3_5ForConditionalGeneration,
        Qwen3_5MoeForConditionalGeneration,
        Qwen3NextAttention,
    )

    assert issubclass(Qwen3_5ForConditionalGeneration, _CommunityQwen3_5)
    assert issubclass(Qwen3_5MoeForConditionalGeneration, _CommunityQwen3_5Moe)
    assert issubclass(Qwen3NextAttention, _CommunityQwen3NextAttention)


def test_qwen3_5_attention_fusion_swaps_community_attention():
    from vllm.model_executor.models.qwen3_next import (
        Qwen3NextAttention as _CommunityQwen3NextAttention,
    )

    from vllm_iluvatar.model_executor.models import qwen3_5 as ilu_qwen3_5

    attention = object.__new__(_CommunityQwen3NextAttention)
    model = type("Model", (), {})()
    model.layers = [type("Layer", (), {"self_attn": attention})()]

    ilu_qwen3_5.qwen35_attention_fusion(model)

    assert attention.__class__ is ilu_qwen3_5.Qwen3NextAttention


def _strided_2d(
    rows: int, columns: int, padding: int, dtype: torch.dtype
) -> torch.Tensor:
    storage = torch.randn(rows, columns + padding, dtype=dtype, device="cuda")
    result = storage[:, :columns]
    assert result.stride(0) > result.size(1)
    assert result.stride(1) == 1
    return result


def _qwen3_5_gate_reference(
    q_gate: torch.Tensor,
    k: torch.Tensor,
    q_weight: torch.Tensor,
    k_weight: torch.Tensor,
    epsilon: float,
    num_q_heads: int,
    num_kv_heads: int,
    head_dim: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    num_tokens = q_gate.shape[0]
    q_gate_heads = q_gate.view(num_tokens, num_q_heads, 2 * head_dim)
    q, gate = torch.chunk(q_gate_heads, 2, dim=-1)
    k_heads = k.view(num_tokens, num_kv_heads, head_dim)

    def norm(x: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
        variance = x.float().square().mean(dim=-1, keepdim=True)
        return (
            x.float() * torch.rsqrt(variance + epsilon) * (weight.float() + 1.0)
        ).to(x.dtype)

    return (
        norm(q, q_weight).reshape(num_tokens, -1).contiguous(),
        norm(k_heads, k_weight).reshape(num_tokens, -1).contiguous(),
        gate.reshape(num_tokens, -1).contiguous(),
    )


@requires_cuda
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@pytest.mark.parametrize("head_dim", [128, 256])
@torch.inference_mode()
def test_qwen3_5_fused_qk_rmsnorm_gate_matches_reference(
    dtype: torch.dtype, head_dim: int
) -> None:
    torch.manual_seed(0)
    num_tokens, num_q_heads, num_kv_heads = 37, 8, 2
    epsilon = 1e-6
    q_gate = _strided_2d(
        num_tokens, num_q_heads * 2 * head_dim, padding=74, dtype=dtype
    )
    k = _strided_2d(num_tokens, num_kv_heads * head_dim, padding=42, dtype=dtype)
    q_weight = torch.randn(head_dim, dtype=dtype, device="cuda")
    k_weight = torch.randn(head_dim, dtype=dtype, device="cuda")

    expected = _qwen3_5_gate_reference(
        q_gate,
        k,
        q_weight,
        k_weight,
        epsilon,
        num_q_heads,
        num_kv_heads,
        head_dim,
    )
    actual = torch.ops._C.fused_qk_rmsnorm_gate(
        q_gate,
        k,
        q_weight,
        k_weight,
        epsilon,
        num_q_heads,
        num_kv_heads,
        head_dim,
    )

    for output, reference in zip(actual[:2], expected[:2]):
        assert output.is_contiguous()
        torch.testing.assert_close(output, reference, atol=2e-3, rtol=6e-3)
    assert actual[2].is_contiguous()
    torch.testing.assert_close(actual[2], expected[2], atol=0, rtol=0)


@requires_cuda
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@torch.inference_mode()
def test_qwen3_5_fused_qk_rmsnorm_gate_opcheck(dtype: torch.dtype) -> None:
    num_tokens, num_q_heads, num_kv_heads, head_dim = 4, 2, 1, 128
    q_gate = torch.randn(
        num_tokens, num_q_heads * 2 * head_dim, dtype=dtype, device="cuda"
    )
    k = torch.randn(num_tokens, num_kv_heads * head_dim, dtype=dtype, device="cuda")
    q_weight = torch.randn(head_dim, dtype=dtype, device="cuda")
    k_weight = torch.randn(head_dim, dtype=dtype, device="cuda")

    torch.library.opcheck(
        torch.ops._C.fused_qk_rmsnorm_gate,
        (
            q_gate,
            k,
            q_weight,
            k_weight,
            1e-6,
            num_q_heads,
            num_kv_heads,
            head_dim,
        ),
    )


@requires_cuda
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
@pytest.mark.parametrize("cache_dtype", [torch.bfloat16, torch.float16])
@pytest.mark.parametrize("position_dtype", [torch.int64])
@pytest.mark.parametrize("head_dim,rotary_dim", [(256, 64)])
@torch.inference_mode()
def test_qwen3_5_fused_qk_rmsnorm_rope_gate_matches_reference(
    dtype: torch.dtype,
    cache_dtype: torch.dtype,
    position_dtype: torch.dtype,
    head_dim: int,
    rotary_dim: int,
) -> None:
    torch.manual_seed(0)
    num_tokens, num_q_heads, num_kv_heads = 8, 8, 1
    max_position = 8192
    epsilon = 1e-6
    q_gate = _strided_2d(
        num_tokens, num_q_heads * 2 * head_dim, padding=74, dtype=dtype
    )
    k = _strided_2d(num_tokens, num_kv_heads * head_dim, padding=42, dtype=dtype)
    q_weight = torch.randn(head_dim, dtype=dtype, device="cuda")
    k_weight = torch.randn(head_dim, dtype=dtype, device="cuda")
    positions = torch.randint(
        0, max_position, (num_tokens,), dtype=position_dtype, device="cuda"
    )
    angles = torch.randn(
        max_position, rotary_dim // 2, dtype=torch.float32, device="cuda"
    )
    cos_sin_cache = torch.cat((angles.cos(), angles.sin()), dim=-1).to(cache_dtype)

    expected = triton_fused_qk_rmsnorm_rope_gate(
        q_gate,
        k,
        q_weight.float() + 1.0,
        k_weight.float() + 1.0,
        cos_sin_cache,
        positions,
        epsilon,
        num_q_heads,
        num_kv_heads,
        head_dim,
        rotary_dim,
    )
    actual = torch.ops._C.fused_qk_rmsnorm_rope_gate(
        q_gate,
        k,
        q_weight,
        k_weight,
        cos_sin_cache,
        positions,
        epsilon,
        num_q_heads,
        num_kv_heads,
        head_dim,
        rotary_dim,
    )

    for output, reference in zip(actual[:2], expected[:2]):
        assert output.is_contiguous()
        torch.testing.assert_close(output, reference, atol=2e-2, rtol=5e-3)
    assert actual[2].is_contiguous()
    torch.testing.assert_close(actual[2], expected[2], atol=0, rtol=0)


@requires_cuda
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@torch.inference_mode()
def test_qwen3_5_fused_qk_rmsnorm_rope_gate_opcheck(dtype: torch.dtype) -> None:
    num_tokens, num_q_heads, num_kv_heads, head_dim = 4, 2, 1, 128
    q_gate = torch.randn(
        num_tokens, num_q_heads * 2 * head_dim, dtype=dtype, device="cuda"
    )
    k = torch.randn(num_tokens, num_kv_heads * head_dim, dtype=dtype, device="cuda")
    q_weight = torch.randn(head_dim, dtype=dtype, device="cuda")
    k_weight = torch.randn(head_dim, dtype=dtype, device="cuda")
    cache = torch.randn(32, head_dim, dtype=torch.float32, device="cuda")
    positions = torch.randint(0, 32, (num_tokens,), device="cuda")

    torch.library.opcheck(
        torch.ops._C.fused_qk_rmsnorm_rope_gate,
        (
            q_gate,
            k,
            q_weight,
            k_weight,
            cache,
            positions,
            1e-6,
            num_q_heads,
            num_kv_heads,
            head_dim,
            head_dim,
        ),
    )


def test_qwen3_5_dense_fp8_fusion_swaps_dense_only_on_ivcore30(monkeypatch):
    from vllm.model_executor.models.qwen2_moe import Qwen2MoeMLP as _CommunityMLP
    from vllm.model_executor.models.qwen3_5 import (
        Qwen3_5DecoderLayer as _CommunityLayer,
    )

    from vllm_iluvatar.model_executor.models import qwen3_5 as ilu_qwen3_5

    # Non-ivcore30 must leave community classes untouched.
    dense_layer = object.__new__(_CommunityLayer)
    torch.nn.Module.__init__(dense_layer)
    dense_mlp = object.__new__(_CommunityMLP)
    torch.nn.Module.__init__(dense_mlp)
    dense_mlp.expert_gate = None
    dense_layer.mlp = dense_mlp
    gated_mlp = object.__new__(_CommunityMLP)
    torch.nn.Module.__init__(gated_mlp)
    gated_mlp.expert_gate = object()
    other_layer = type("OtherLayer", (), {"mlp": gated_mlp})()
    model = type("Model", (), {"layers": [dense_layer, other_layer]})()

    monkeypatch.setattr(ilu_qwen3_5, "is_ivcore30", lambda: False)
    ilu_qwen3_5.qwen35_dense_fp8_fusion(model)
    assert dense_layer.__class__ is _CommunityLayer
    assert dense_mlp.__class__ is _CommunityMLP

    # ivcore30 swaps dense Qwen3_5DecoderLayer and ungated Qwen2MoeMLP only.
    monkeypatch.setattr(ilu_qwen3_5, "is_ivcore30", lambda: True)
    ilu_qwen3_5.qwen35_dense_fp8_fusion(model)
    assert dense_layer.__class__ is ilu_qwen3_5.Qwen3_5DenseFp8DecoderLayer
    assert dense_mlp.__class__ is ilu_qwen3_5.Qwen3_5DenseFp8MLP
    assert other_layer.__class__.__name__ == "OtherLayer"
    assert gated_mlp.__class__ is _CommunityMLP


@requires_corex30
@pytest.mark.parametrize("with_residual", [False, True])
@torch.inference_mode()
def test_qwen3_5_gemma_norm_fp8_matches_unfused(with_residual):
    import ixformer.inference.functions as ops

    from vllm_iluvatar.model_executor.models import qwen3_5 as qwen

    gen = torch.Generator(device="cuda").manual_seed(458)
    opts = dict(device="cuda", dtype=torch.bfloat16, generator=gen)
    x = torch.randn((32, 4096), **opts)
    residual = torch.randn(x.shape, **opts) if with_residual else None
    norm = torch.nn.Module()
    norm.weight = torch.randn((4096,), **opts) * 0.25
    norm.variance_epsilon = 1e-6
    assert qwen._ixf_supports_gemma_rms_norm_fp8()
    assert qwen._can_use_fused_gemma_norm_fp8(x, residual, norm)

    # Gemma uses a zero-centered weight. Compute the reference before the
    # fused op can overwrite hidden states and the residual in place.
    residual_ref = x.clone() if residual is None else x + residual
    y = residual_ref.float()
    y = y * torch.rsqrt(y.square().mean(-1, keepdim=True) + norm.variance_epsilon)
    norm_ref = (y * (1 + norm.weight.float())).bfloat16()
    q_ref, s_ref = ops.fp8_per_token_dynamic_scaled(norm_ref)
    out, summed, q, scale = qwen._fused_gemma_norm_fp8(x, residual, norm)
    torch.testing.assert_close(summed, residual_ref, atol=0, rtol=0)
    torch.testing.assert_close(out, norm_ref, atol=2e-2, rtol=2e-2)
    torch.testing.assert_close(scale, s_ref, atol=1e-5, rtol=2e-2)
    torch.testing.assert_close(
        q.float() * scale.view(-1, 1),
        q_ref.float() * s_ref.view(-1, 1),
        rtol=3e-2,
        atol=8e-2,
    )


def test_qwen3_5_dense_fp8_decoder_layer_prequant_and_cleanup(monkeypatch):
    import sys
    from types import SimpleNamespace

    from vllm_iluvatar.model_executor.kernels.linear.scaled_mm import (
        ilu_fp8_block_scaled_mm as mm,
    )
    from vllm_iluvatar.model_executor.models import qwen3_5 as ilu_qwen3_5

    # Ensure deterministic non-overlapping 16B-aligned pointers via explicit storage.
    h_buf = torch.randn(20, 64, dtype=torch.bfloat16)
    r_buf = torch.randn(20, 64, dtype=torch.bfloat16)
    w_buf = torch.randn(64, dtype=torch.bfloat16)

    def _aligned_fake(t: torch.Tensor, base_ptr: int) -> torch.Tensor:
        class _PtrTensor(torch.Tensor):
            @property
            def is_cuda(self) -> bool:
                return True

            def data_ptr(self) -> int:
                return base_ptr

        return t.as_subclass(_PtrTensor)

    h = _aligned_fake(h_buf, 0x10000)
    r = _aligned_fake(r_buf, 0x20000)
    w = _aligned_fake(w_buf, 0x30000)

    fused_calls: list[bool] = []
    seen_prequant: list[bool] = []

    def _fake_fused(hidden, weight, eps, *, residual=None, add_unit_offset=False):
        fused_calls.append(add_unit_offset)
        norm_out = _aligned_fake(
            torch.ones_like(hidden), 0x40000 + len(fused_calls) * 0x10000
        )
        res_out = residual
        fp8 = torch.zeros_like(hidden, dtype=torch.float8_e4m3fn)
        scale = torch.ones(hidden.shape[0], dtype=torch.float32)
        return norm_out, res_out, fp8, scale

    fake_ixf = SimpleNamespace(fused_add_rms_norm_fp8_quant=_fake_fused)
    fake_inf = SimpleNamespace(functions=fake_ixf)
    fake_pkg = SimpleNamespace(inference=fake_inf)
    monkeypatch.setitem(sys.modules, "ixformer", fake_pkg)
    monkeypatch.setitem(sys.modules, "ixformer.inference", fake_inf)
    monkeypatch.setitem(sys.modules, "ixformer.inference.functions", fake_ixf)
    monkeypatch.setattr(ilu_qwen3_5, "is_ivcore30", lambda: True)
    monkeypatch.setattr(mm.torch.cuda, "is_current_stream_capturing", lambda: True)
    ilu_qwen3_5._ixf_supports_gemma_rms_norm_fp8.cache_clear()
    monkeypatch.setattr(ilu_qwen3_5, "uses_fp8_activation_prequant", lambda proj: True)

    layer = object.__new__(ilu_qwen3_5.Qwen3_5DenseFp8DecoderLayer)
    torch.nn.Module.__init__(layer)
    layer.use_attn_reduce_scatter_for_moe = False
    layer.layer_type = "full_attention"
    layer.layer_scale = False
    layer.input_layernorm = SimpleNamespace(weight=w, variance_epsilon=1e-6)
    layer.post_attention_layernorm = SimpleNamespace(weight=w, variance_epsilon=1e-6)

    def _fake_attn(*, hidden_states, positions):
        seen_prequant.append(mm.lookup_activation_prequant(hidden_states) is not None)
        return _aligned_fake(torch.ones_like(hidden_states), 0x80000)

    def _fake_mlp(inp):
        seen_prequant.append(mm.lookup_activation_prequant(inp) is not None)
        return inp

    layer.self_attn = type(
        "_Attn",
        (),
        {"qkv_proj": object(), "__call__": lambda self, **kw: _fake_attn(**kw)},
    )()
    layer.mlp = type(
        "_Mlp",
        (),
        {
            "gate_up_proj": object(),
            "expert_gate": None,
            "__call__": lambda self, inp: _fake_mlp(inp),
        },
    )()

    pos = torch.arange(20, dtype=torch.int64)
    out_h, out_r = layer.forward(h, r, pos)
    assert fused_calls == [True, True]
    assert seen_prequant == [True, True]
    assert out_r is r
    assert not getattr(mm._PREQUANT_LOCAL, "entries", {})

    # Verify exception inside attention still cleans up _PREQUANT_LOCAL via finally.
    def _boom(**kw):
        assert mm.lookup_activation_prequant(kw["hidden_states"]) is not None
        raise RuntimeError("injected attention failure")

    layer.self_attn = type(
        "_BoomAttn",
        (),
        {"qkv_proj": object(), "__call__": lambda self, **kw: _boom(**kw)},
    )()
    with pytest.raises(RuntimeError, match="injected attention failure"):
        layer.forward(h, r, pos)
    assert not getattr(mm._PREQUANT_LOCAL, "entries", {})
    ilu_qwen3_5._ixf_supports_gemma_rms_norm_fp8.cache_clear()


def test_qwen3_5_dense_fp8_mlp_guards_and_fallback(monkeypatch):
    import sys
    from types import SimpleNamespace

    from vllm_iluvatar.model_executor.kernels.linear.scaled_mm import (
        ilu_fp8_block_scaled_mm as mm,
    )
    from vllm_iluvatar.model_executor.models import qwen3_5 as ilu_qwen3_5

    def _aligned_fake(t: torch.Tensor, base_ptr: int) -> torch.Tensor:
        class _PtrTensor(torch.Tensor):
            @property
            def is_cuda(self) -> bool:
                return True

            def data_ptr(self) -> int:
                return base_ptr

        return t.as_subclass(_PtrTensor)

    swiglu_calls: list[str] = []
    act_fn_calls: list[int] = []

    def _fake_swiglu(inp, act_type="swiglu"):
        swiglu_calls.append(act_type)
        m, two_k = inp.shape
        return (
            torch.zeros((m, two_k // 2), dtype=torch.float8_e4m3fn),
            torch.ones((m,), dtype=torch.float32),
        )

    fake_ixf = SimpleNamespace(activation_dynamic_scaled_fp8=_fake_swiglu)
    fake_inf = SimpleNamespace(functions=fake_ixf)
    fake_pkg = SimpleNamespace(inference=fake_inf)
    monkeypatch.setitem(sys.modules, "ixformer", fake_pkg)
    monkeypatch.setitem(sys.modules, "ixformer.inference", fake_inf)
    monkeypatch.setitem(sys.modules, "ixformer.inference.functions", fake_ixf)
    monkeypatch.setattr(ilu_qwen3_5, "is_ivcore30", lambda: True)
    monkeypatch.setattr(mm.torch.cuda, "is_current_stream_capturing", lambda: True)
    ilu_qwen3_5._ixf_supports_swiglu_fp8.cache_clear()

    mlp = object.__new__(ilu_qwen3_5.Qwen3_5DenseFp8MLP)
    torch.nn.Module.__init__(mlp)
    mlp.expert_gate = None
    mlp.act_fn = lambda gu: (
        act_fn_calls.append(gu.shape[0]) or gu[:, : gu.shape[1] // 2]
    )

    prequant_hits: list[bool] = []
    mlp.down_proj = lambda inp: (
        prequant_hits.append(mm.lookup_activation_prequant(inp) is not None)
        or (inp, None)
    )

    # 1. M=20, K=32 (2K=64), 16B aligned, uses_fp8_activation_prequant=True -> fused hit.
    monkeypatch.setattr(ilu_qwen3_5, "uses_fp8_activation_prequant", lambda proj: True)
    mlp.gate_up_proj = lambda x: (
        _aligned_fake(torch.randn(20, 64, dtype=torch.bfloat16), 0x10000),
        None,
    )
    mlp.forward(torch.empty(20, 32))
    assert swiglu_calls == ["swiglu"]
    assert prequant_hits == [True]
    assert act_fn_calls == []
    assert not getattr(mm._PREQUANT_LOCAL, "entries", {})

    # 2. Small-M decode (M=8 <= 16) -> fallback to act_fn (keeps TN_V2 GEMV intact).
    mlp.gate_up_proj = lambda x: (
        _aligned_fake(torch.randn(8, 64, dtype=torch.bfloat16), 0x20000),
        None,
    )
    mlp.forward(torch.empty(8, 32))
    assert len(swiglu_calls) == 1
    assert act_fn_calls == [8]

    # 3. Unaligned pointer (base_ptr=0x20002) -> fallback to act_fn.
    mlp.gate_up_proj = lambda x: (
        _aligned_fake(torch.randn(20, 64, dtype=torch.bfloat16), 0x20002),
        None,
    )
    mlp.forward(torch.empty(20, 32))
    assert len(swiglu_calls) == 1
    assert act_fn_calls == [8, 20]

    # 4. uses_fp8_activation_prequant=False (e.g. native 2D block-scaled) -> MUST fallback!
    monkeypatch.setattr(ilu_qwen3_5, "uses_fp8_activation_prequant", lambda proj: False)
    mlp.gate_up_proj = lambda x: (
        _aligned_fake(torch.randn(20, 64, dtype=torch.bfloat16), 0x30000),
        None,
    )
    mlp.forward(torch.empty(20, 32))
    assert len(swiglu_calls) == 1
    assert act_fn_calls == [8, 20, 20]
    ilu_qwen3_5._ixf_supports_swiglu_fp8.cache_clear()


@requires_corex30
@pytest.mark.parametrize("tokens", [16, 17])
@pytest.mark.parametrize("weight_dtype", [torch.bfloat16, torch.float8_e4m3fn])
def test_dense_mlp_fullgraph_uses_unfused_path(monkeypatch, tokens, weight_dtype):
    from types import SimpleNamespace

    from vllm_iluvatar.model_executor.kernels.linear.scaled_mm import (
        ilu_fp8_block_scaled_mm as mm,
    )
    from vllm_iluvatar.model_executor.models.qwen3_5 import Qwen3_5DenseFp8MLP

    monkeypatch.setattr(mm.ilu_envs, "VLLM_ILU_FP8_BLOCK_SCALED_NATIVE", False)

    class Projection(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.weight = torch.nn.Parameter(
                torch.randn(64, 64, device="cuda").to(weight_dtype),
                requires_grad=False,
            )

        def forward(self, x):
            return torch.nn.functional.linear(x, self.weight.to(x.dtype)), None

    mlp = object.__new__(Qwen3_5DenseFp8MLP)
    torch.nn.Module.__init__(mlp)
    mlp.expert_gate = None
    mlp.gate_up_proj = lambda x: (x, None)
    mlp.act_fn = lambda x: torch.nn.functional.silu(x[:, :64]) * x[:, 64:]
    mlp.down_proj = Projection()
    fp8 = weight_dtype == torch.float8_e4m3fn
    if fp8:
        mlp.down_proj.weight_scale_inv = torch.ones(64, device="cuda")
        mlp.down_proj.quant_method = SimpleNamespace(
            block_quant=True, fp8_linear=object.__new__(mm.IluFp8BlockScaledMMKernel)
        )
    assert mm.uses_fp8_activation_prequant(mlp.down_proj) is fp8
    x = torch.randn(tokens, 128, device="cuda", dtype=torch.bfloat16)
    expected, _ = mlp.down_proj(mlp.act_fn(x))
    compiled = torch.compile(mlp, backend="eager", fullgraph=True)
    torch.testing.assert_close(compiled(x), expected)
