# SPDX-License-Identifier: Apache-2.0
"""Model-agnostic optional hook for fused MoE FP8 input quantize+expand.

Public MoE backends check this hook without importing any model package.
A worker-scoped optimizer may register a callable on activation and MUST
clear it with ``register_moe_expand_fp8_hook(None)`` on deactivation/shutdown.
"""

from __future__ import annotations

from collections.abc import Callable

import torch

MoEExpandFP8Hook = Callable[
    [torch.Tensor, torch.Tensor, torch.Tensor, int, torch.Tensor | None],
    tuple[torch.Tensor, torch.Tensor] | None,
]

_MOE_EXPAND_FP8_HOOK: MoEExpandFP8Hook | None = None


def register_moe_expand_fp8_hook(hook: MoEExpandFP8Hook | None) -> None:
    """Register or clear the optional fused MoE input FP8 expand hook."""
    global _MOE_EXPAND_FP8_HOOK
    _MOE_EXPAND_FP8_HOOK = hook


def get_moe_expand_fp8_hook() -> MoEExpandFP8Hook | None:
    """Return the currently registered fused MoE input FP8 expand hook, if any."""
    return _MOE_EXPAND_FP8_HOOK
