# SPDX-License-Identifier: Apache-2.0
"""opt_nixl default-ON even-align for V4.1 remote prefix replay."""

from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch
from vllm.v1.kv_cache_interface import MLAAttentionSpec, SlidingWindowMLASpec

from vllm_iluvatar.distributed.kv_transfer.kv_connector.v1.opt_nixl.scheduler import (
    resolve_prefix_replay_alignment,
)


def _v41_config():
    return SimpleNamespace(
        model_config=SimpleNamespace(
            hf_config=SimpleNamespace(model_type="deepseek_v41")
        )
    )


def _v41_specs(swa_block_size=64) -> set:
    main_cr2 = MLAAttentionSpec(
        block_size=128,
        num_kv_heads=1,
        head_size=512,
        dtype=torch.uint8,
        tokens_per_state=2,
        state_content_bytes=584,
        cache_dtype_str="fp8_ds_mla",
        model_version="deepseek_v4",
    )
    swa = SlidingWindowMLASpec(
        block_size=swa_block_size,
        num_kv_heads=1,
        head_size=512,
        dtype=torch.uint8,
        sliding_window=128,
        bounded_replay=True,
        state_content_bytes=584,
        cache_dtype_str="fp8_ds_mla",
        model_version="deepseek_v4",
    )
    return {main_cr2, swa}


@pytest.fixture(autouse=True)
def _clear_align2(monkeypatch):
    monkeypatch.delenv("VLLM_ILU_V41_REMOTE_REPLAY_ALIGN2", raising=False)


@pytest.mark.parametrize("swa_block_size", [64, 128])
def test_opt_nixl_align2_defaults_on_for_v41_consumer(swa_block_size):
    assert (
        resolve_prefix_replay_alignment(
            _v41_config(),
            all_specs=_v41_specs(swa_block_size),
            is_consumer=True,
            has_mamba=False,
        )
        == 2
    )


def test_opt_nixl_align2_off_when_env_disabled(monkeypatch):
    monkeypatch.setenv("VLLM_ILU_V41_REMOTE_REPLAY_ALIGN2", "0")
    assert (
        resolve_prefix_replay_alignment(
            _v41_config(),
            all_specs=_v41_specs(),
            is_consumer=True,
            has_mamba=False,
        )
        is None
    )


def test_opt_nixl_align2_uses_nested_text_config():
    """Match push/pull ``is_dsv41_config`` on composite hf_config.text_config."""
    cfg = SimpleNamespace(
        model_config=SimpleNamespace(
            hf_text_config=None,
            hf_config=SimpleNamespace(
                model_type="wrapper",
                text_config=SimpleNamespace(model_type="deepseek_v41"),
            ),
        )
    )
    assert (
        resolve_prefix_replay_alignment(
            cfg,
            all_specs=_v41_specs(),
            is_consumer=True,
            has_mamba=False,
        )
        == 2
    )
