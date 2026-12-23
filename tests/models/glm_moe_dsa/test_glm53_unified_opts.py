# SPDX-License-Identifier: Apache-2.0
"""Unit tests for verified GLM-5.3 unified optimizations."""

from __future__ import annotations

import pytest
import torch
from conftest import requires_corex30

from vllm_iluvatar import envs as ilu_envs
from vllm_iluvatar.models.glm_moe_dsa import attention, mtp
from vllm_iluvatar.models.glm_moe_dsa.attention import maybe_swap_fp8_indexer_weight
from vllm_iluvatar.models.glm_moe_dsa.fp8_mtp import IluGlmMoeDsaFp8MultiTokenPredictor
from vllm_iluvatar.models.glm_moe_dsa.mtp import (
    IluGlmMoeDsaMultiTokenPredictor,
    IluGlmMoeDsaMultiTokenPredictorLayer,
)


def test_glm53_opt_in_envs_default_off(monkeypatch):
    """All new GLM-5.3 perf switches must default off / 0."""
    for name in (
        "VLLM_ILU_GLM_MTP_FP8_EH_PROJ",
        "VLLM_ILU_GLM_IXMM_LL_DECODE",
        "VLLM_ILU_GLM_IXMM_LL_MAX_TOKENS",
        "VLLM_ILU_GLM_DSA_FUSED_INDEXER_META",
        "VLLM_ILU_SKIP_BF16_INDEXER_EXTERIOR_FILL",
    ):
        monkeypatch.delenv(name, raising=False)
    assert ilu_envs.VLLM_ILU_GLM_MTP_FP8_EH_PROJ is False
    assert ilu_envs.VLLM_ILU_GLM_IXMM_LL_DECODE is False
    assert ilu_envs.VLLM_ILU_GLM_IXMM_LL_MAX_TOKENS == 0
    assert ilu_envs.VLLM_ILU_GLM_DSA_FUSED_INDEXER_META is False
    assert ilu_envs.VLLM_ILU_SKIP_BF16_INDEXER_EXTERIOR_FILL is False

    monkeypatch.setenv("VLLM_ILU_GLM_MTP_FP8_EH_PROJ", "1")
    monkeypatch.setenv("VLLM_ILU_GLM_IXMM_LL_DECODE", "1")
    monkeypatch.setenv("VLLM_ILU_GLM_IXMM_LL_MAX_TOKENS", "32")
    monkeypatch.setenv("VLLM_ILU_GLM_DSA_FUSED_INDEXER_META", "1")
    monkeypatch.setenv("VLLM_ILU_SKIP_BF16_INDEXER_EXTERIOR_FILL", "1")
    assert ilu_envs.VLLM_ILU_GLM_MTP_FP8_EH_PROJ is True
    assert ilu_envs.VLLM_ILU_GLM_IXMM_LL_DECODE is True
    assert ilu_envs.VLLM_ILU_GLM_IXMM_LL_MAX_TOKENS == 32
    assert ilu_envs.VLLM_ILU_GLM_DSA_FUSED_INDEXER_META is True
    assert ilu_envs.VLLM_ILU_SKIP_BF16_INDEXER_EXTERIOR_FILL is True


@pytest.mark.parametrize("tg300", [False, True])
def test_glm_indexer_only_changes_layout_on_tg300(monkeypatch, tg300):
    from vllm_iluvatar.ilu_util import arch

    monkeypatch.setattr(arch, "is_ivcore30", lambda: tg300)
    monkeypatch.delenv("VLLM_ILU_INDEXER_KV_DTYPE", raising=False)
    assert attention._resolve_glm_dsa_indexer_kv_dtype() == "bf16"
    monkeypatch.setenv("VLLM_ILU_INDEXER_KV_DTYPE", "fp8")
    assert attention._resolve_glm_dsa_indexer_kv_dtype() == ("fp8" if tg300 else "bf16")


@pytest.mark.parametrize("tg300", [False, True])
def test_mtp_forward_single_shared_head_norm_and_no_double_norm(monkeypatch, tg300):
    """The projection receives one final norm on both architectures."""
    monkeypatch.setattr(mtp, "is_ivcore30", lambda: tg300)
    norm_calls: list[bool] = []

    class _FakeNorm(torch.nn.Module):
        def __init__(self, dim: int) -> None:
            super().__init__()
            self.weight = torch.nn.Parameter(torch.ones(dim))
            self.variance_epsilon = 1e-6

        def forward(self, x: torch.Tensor, residual: torch.Tensor | None = None):
            norm_calls.append(residual is not None)
            if residual is not None:
                return (x + residual) * 2.0, residual
            return x * 2.0

    layer = IluGlmMoeDsaMultiTokenPredictorLayer.__new__(
        IluGlmMoeDsaMultiTokenPredictorLayer
    )
    torch.nn.Module.__init__(layer)
    layer.enorm = _FakeNorm(8)
    layer.hnorm = _FakeNorm(8)
    layer.eh_proj = lambda t: t[:, :8]
    layer.mtp_block = lambda positions, hidden_states, residual=None: (
        hidden_states,
        torch.ones_like(hidden_states),
    )
    sh = torch.nn.Module()
    sh.norm = _FakeNorm(8)
    sh.head = "fake_head"
    sh.forward = sh.norm.forward
    layer.shared_head = sh

    pos = torch.tensor([1, 2], dtype=torch.int64)
    emb = torch.ones((2, 8))
    prev = torch.ones((2, 8))
    logits_h, recycle_h = layer.forward(None, pos, prev, inputs_embeds=emb)
    assert (logits_h is recycle_h) == tg300
    assert norm_calls == [False, False, tg300]
    torch.testing.assert_close(recycle_h, torch.full_like(emb, 6.0))

    # The logits and recycle paths must agree, including on ivcore11.
    pred = IluGlmMoeDsaMultiTokenPredictor.__new__(IluGlmMoeDsaMultiTokenPredictor)
    torch.nn.Module.__init__(pred)
    pred.mtp_start_layer_idx = 78
    pred.num_mtp_layers = 1
    pred.layers = torch.nn.ModuleDict({"78": layer})
    seen: dict[str, object] = {}
    pred.logits_processor = lambda head, h: (seen.update(head=head, h=h) or h)
    out = pred.compute_logits(logits_h, spec_step_idx=0)
    assert seen["head"] == "fake_head"
    assert (seen["h"] is logits_h) == tg300
    torch.testing.assert_close(out, recycle_h)

    # The FP8 proxy follows the same contract as the regular head.
    fp8_pred = IluGlmMoeDsaFp8MultiTokenPredictor.__new__(
        IluGlmMoeDsaFp8MultiTokenPredictor
    )
    torch.nn.Module.__init__(fp8_pred)
    fp8_pred.mtp_start_layer_idx = 78
    fp8_pred.num_mtp_layers = 1
    layer._fp8_head_proxy = "fake_fp8_proxy"
    fp8_pred.layers = torch.nn.ModuleDict({"78": layer})
    fp8_seen: dict[str, object] = {}

    class _FakeLogitsProcessor:
        head_dtype = None

        def __call__(self, head, h):
            fp8_seen.update(head=head, h=h)
            return h

    fp8_pred.logits_processor = _FakeLogitsProcessor()
    fp8_pred.compute_logits(logits_h, spec_step_idx=0)
    assert fp8_seen["head"] == "fake_fp8_proxy"
    assert (fp8_seen["h"] is logits_h) == tg300
    torch.testing.assert_close(fp8_seen["h"], recycle_h)
    assert len(norm_calls) == (3 if tg300 else 5)


def test_maybe_swap_fp8_indexer_weight_invariance_and_filtering():
    """Verify [0:64] <-> [64:128] permutation preserves dot product & filters scales."""
    head_dim = 128
    q = torch.randn(4 * head_dim, 16)
    k = torch.randn(head_dim, 16)
    q_swapped = maybe_swap_fp8_indexer_weight(
        "model.layers.0.self_attn.indexer.wq_b.weight", q, head_dim=head_dim
    )
    k_swapped = maybe_swap_fp8_indexer_weight(
        "model.layers.0.self_attn.indexer.wk.weight", k, head_dim=head_dim
    )
    torch.testing.assert_close(q_swapped[:64], q[64:128])
    torch.testing.assert_close(q_swapped[64:128], q[:64])

    x = torch.randn(3, 16)
    q_orig = (x @ q.T).view(3, 4, head_dim)
    k_orig = x @ k.T
    q_perm = (x @ q_swapped.T).view(3, 4, head_dim)
    k_perm = x @ k_swapped.T
    torch.testing.assert_close(
        (q_orig * k_orig.unsqueeze(1)).sum(-1),
        (q_perm * k_perm.unsqueeze(1)).sum(-1),
        atol=1e-5,
        rtol=1e-5,
    )

    # 1D and [H*D, 1] per-channel scales swap; 2D block scales and non-indexer stay put.
    s1d = torch.arange(4 * head_dim, dtype=torch.float32)
    s1d_out = maybe_swap_fp8_indexer_weight(
        "model.layers.0.self_attn.indexer.wq_b.weight_scale_inv", s1d, head_dim=head_dim
    )
    assert torch.equal(s1d_out[:64], s1d[64:128])

    s2d_block = torch.randn(4, 8)
    s2d_out = maybe_swap_fp8_indexer_weight(
        "model.layers.0.self_attn.indexer.wq_b.weight_scale_inv",
        s2d_block,
        head_dim=head_dim,
    )
    assert s2d_out is s2d_block

    other = torch.randn(head_dim, 16)
    assert maybe_swap_fp8_indexer_weight("model.layers.0.mlp.weight", other) is other


@requires_corex30
@torch.inference_mode()
def test_fp8_eh_proj_reload_preserves_checkpoint_and_graph(monkeypatch):
    from types import SimpleNamespace

    from vllm_iluvatar.models.glm_moe_dsa import fp8_mtp

    monkeypatch.setattr(fp8_mtp.envs, "VLLM_ILU_GLM_MTP_FP8_EH_PROJ", True)
    monkeypatch.setattr(fp8_mtp.envs, "VLLM_ILU_GLM_MTP_FP8_LM_HEAD", False)
    monkeypatch.setattr(mtp, "fused_moe_make_expert_params_mapping", lambda *a, **k: [])
    layer = object.__new__(fp8_mtp.IluGlmMoeDsaFp8MultiTokenPredictorLayer)
    torch.nn.Module.__init__(layer)
    layer.eh_proj = torch.nn.Linear(
        512, 256, bias=False, device="cuda", dtype=torch.bfloat16
    )
    draft = object.__new__(fp8_mtp.IluGlmMoeDsaFp8MTP)
    torch.nn.Module.__init__(draft)
    draft.config = SimpleNamespace(
        num_hidden_layers=78, num_nextn_predict_layers=1, n_routed_experts=0
    )
    draft.model = torch.nn.Module()
    draft.model.mtp_start_layer_idx = 78
    draft.model.num_mtp_layers = 1
    draft.model.layers = torch.nn.ModuleDict({"78": layer})
    key = "model.layers.78.eh_proj.weight"
    weight = layer.eh_proj.weight
    assert draft.load_weights([(key, torch.ones_like(weight))]) == {key}
    assert dict(draft.named_parameters())[key] is weight
    assert set(draft.state_dict()) == {key}
    assert layer._fp8_eh_weight is not None
    x = torch.ones(32, 512, device="cuda", dtype=torch.bfloat16)
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        expected = layer.eh_proj(x)
        torch.testing.assert_close(layer._project_eh(x), expected)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=stream):
            result = layer._project_eh(x)
        graph.replay()
        torch.testing.assert_close(result, expected)
        assert draft.load_weights([(key, torch.zeros_like(weight))]) == {key}
        graph.replay()
        torch.testing.assert_close(result, torch.zeros_like(expected))
        torch.testing.assert_close(layer._project_eh(x), result)
        draft.load_state_dict({key: torch.full_like(weight, -2)})
        graph.replay()
        torch.testing.assert_close(result, -2 * expected)
        torch.testing.assert_close(layer._project_eh(x), result)
    torch.cuda.current_stream().wait_stream(stream)
