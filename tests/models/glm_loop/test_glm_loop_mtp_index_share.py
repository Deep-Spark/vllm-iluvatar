# SPDX-License-Identifier: Apache-2.0
"""Unit tests for GLM-5.4 MTP draft index_share_for_mtp_iteration wiring."""

from __future__ import annotations

from copy import deepcopy
from types import SimpleNamespace

import torch

from vllm_iluvatar import envs as ilu_envs
from vllm_iluvatar.models.glm_loop.config import GlmLoopConfig, GlmLoopTextConfig
from vllm_iluvatar.models.glm_loop.mtp import _GlmLoopMTPInnerModel


def test_glm_loop_config_mtp_share_index_env_and_checkpoint_precedence(monkeypatch):
    # Default env -> enabled on GLM-Loop text config.
    monkeypatch.delenv("VLLM_ILU_GLM_MTP_SHARE_INDEX", raising=False)
    cfg_default = GlmLoopTextConfig()
    assert cfg_default.index_share_for_mtp_iteration is True

    # Explicit checkpoint False is respected when env is unset.
    cfg_ckpt_false = GlmLoopTextConfig(index_share_for_mtp_iteration=False)
    assert cfg_ckpt_false.index_share_for_mtp_iteration is False

    # Explicit env=0 overrides default and checkpoint True.
    monkeypatch.setenv("VLLM_ILU_GLM_MTP_SHARE_INDEX", "0")
    assert ilu_envs.VLLM_ILU_GLM_MTP_SHARE_INDEX is False
    assert GlmLoopTextConfig().index_share_for_mtp_iteration is False
    assert (
        GlmLoopTextConfig(
            index_share_for_mtp_iteration=True
        ).index_share_for_mtp_iteration
        is False
    )

    # Explicit env=1 overrides checkpoint False.
    monkeypatch.setenv("VLLM_ILU_GLM_MTP_SHARE_INDEX", "1")
    assert ilu_envs.VLLM_ILU_GLM_MTP_SHARE_INDEX is True
    assert (
        GlmLoopTextConfig(
            index_share_for_mtp_iteration=False
        ).index_share_for_mtp_iteration
        is True
    )


def test_glm_loop_draft_config_override_preserves_index_share(monkeypatch):
    from vllm_iluvatar.config.speculative import make_hf_config_override

    override = make_hf_config_override(lambda cfg: cfg)

    monkeypatch.setenv("VLLM_ILU_GLM_MTP_SHARE_INDEX", "1")
    outer_on = GlmLoopConfig(architectures=["GlmLoopForConditionalGeneration"])
    draft_on = override(deepcopy(outer_on))
    assert draft_on.model_type == "glm_loop_mtp"
    assert draft_on.architectures == ["GlmLoopMTPModel"]
    assert draft_on.index_share_for_mtp_iteration is True

    monkeypatch.setenv("VLLM_ILU_GLM_MTP_SHARE_INDEX", "0")
    outer_off = GlmLoopConfig(architectures=["GlmLoopForConditionalGeneration"])
    draft_off = override(deepcopy(outer_off))
    assert draft_off.index_share_for_mtp_iteration is False


def test_glm_loop_mtp_inner_model_skip_topk_and_compact_indices():
    inner = _GlmLoopMTPInnerModel()
    buf = torch.arange(24 * 8, dtype=torch.int32).view(24, 8)
    expected_before = buf.clone()
    fake_attn = SimpleNamespace(skip_topk=False, topk_indices_buffer=buf)
    inner.layers = {"78": SimpleNamespace(self_attn=fake_attn)}

    inner.set_skip_topk(True)
    assert fake_attn.skip_topk is True
    inner.set_skip_topk(False)
    assert fake_attn.skip_topk is False

    # Simulate MTP=5 step 0 batch (B=4, q=6 -> 24 tokens) compacting last_token_indices.
    slot_ids = torch.tensor([5, 11, 17, 23], dtype=torch.int64)
    inner.compact_topk_indices(slot_ids)
    assert torch.equal(buf[:4], expected_before[slot_ids])
