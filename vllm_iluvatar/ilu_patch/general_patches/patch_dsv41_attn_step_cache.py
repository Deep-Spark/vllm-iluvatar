# SPDX-License-Identifier: Apache-2.0
"""Scope a per-step metadata cache around ``build_attn_metadata``.

Corresponds to: vllm/v1/worker/gpu/attn_utils.py

Target   : build_attn_metadata
Baseline : v0.31.0 (db9527a468)
Why      : Models with multiple KV-cache groups (e.g. DeepSeek-V4.1 indexer
           groups) invoke ``AttentionMetadataBuilder.build()`` repeatedly with
           identical sequence geometry in the same step. A lightweight
           step-scoped dict lets Iluvatar builders share pure-function prefill
           metadata across groups without copying or patching the body of
           ``build_attn_metadata``.
How      : Wrap ``attn_utils.build_attn_metadata`` in
           ``attn_metadata_step_scope()``.
Scope    : V1 GPU model runner attention metadata build. Zero behavioral
           change when no builder reads the cache.
"""

from __future__ import annotations

import functools
from types import SimpleNamespace
from typing import Any

from vllm_iluvatar.ilu_patch import general_patch as p
from vllm_iluvatar.v1.attention.backends.mla.attn_step_cache import (
    attn_metadata_step_scope,
)


def register() -> None:
    p.register_once(
        __name__,
        _apply,
        detail="scope per-step attention metadata cache in build_attn_metadata",
    )


def _apply() -> None:
    from vllm.v1.worker.gpu import attn_utils

    orig_build = attn_utils.build_attn_metadata

    @functools.wraps(orig_build)
    def build_attn_metadata(*args: Any, **kwargs: Any) -> Any:
        with attn_metadata_step_scope():
            return orig_build(*args, **kwargs)

    p.check_signatures(
        attn_utils,
        SimpleNamespace(build_attn_metadata=build_attn_metadata),
        ["build_attn_metadata"],
        strict=True,
    )
    attn_utils.build_attn_metadata = build_attn_metadata  # type: ignore[assignment]
