# SPDX-License-Identifier: Apache-2.0
"""P2-2: HiSparse must not invent a per-layer SparseMLAIndexGroupBuilder."""

from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch

from vllm_iluvatar.v1.attention.backends.mla.hisparse_helper import (
    require_hisparse_index_group_builder,
)


def test_require_builder_raises_when_hisparse_on_and_builder_missing() -> None:
    cfg = SimpleNamespace(
        attention_config=SimpleNamespace(hisparse_config=object()),
    )
    with pytest.raises(RuntimeError, match="refusing to invent a per-layer builder"):
        require_hisparse_index_group_builder(None, torch.zeros(1, 8), cfg)  # type: ignore[arg-type]


def test_require_builder_ok_when_hisparse_off() -> None:
    cfg = SimpleNamespace(
        attention_config=SimpleNamespace(hisparse_config=None),
    )
    require_hisparse_index_group_builder(None, torch.zeros(1, 8), cfg)  # type: ignore[arg-type]


def test_require_builder_ok_when_builder_provided() -> None:
    cfg = SimpleNamespace(
        attention_config=SimpleNamespace(hisparse_config=object()),
    )
    require_hisparse_index_group_builder(object(), torch.zeros(1, 8), cfg)  # type: ignore[arg-type]


def test_require_builder_ok_without_topk_buffer() -> None:
    cfg = SimpleNamespace(
        attention_config=SimpleNamespace(hisparse_config=object()),
    )
    require_hisparse_index_group_builder(None, None, cfg)  # type: ignore[arg-type]
