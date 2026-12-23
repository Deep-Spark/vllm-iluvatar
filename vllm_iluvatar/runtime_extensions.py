# SPDX-License-Identifier: Apache-2.0
"""Generic callbacks that optional runtime extensions may register."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

_WORKER_INIT_HOOKS: list[Callable[[Any], None]] = []
_DP_VOTE: Callable[[], int] | None = None
_DP_CONSUME: Callable[[Any], None] | None = None
_RAGGED_EXTENSION: Any = None


def register_worker_init_hook(hook: Callable[[Any], None]) -> None:
    if hook not in _WORKER_INIT_HOOKS:
        _WORKER_INIT_HOOKS.append(hook)


def run_worker_init_hooks(vllm_config: Any) -> None:
    for hook in _WORKER_INIT_HOOKS:
        hook(vllm_config)


def register_dp_vote_hooks(
    vote: Callable[[], int], consume: Callable[[Any], None]
) -> None:
    global _DP_VOTE, _DP_CONSUME
    _DP_VOTE = vote
    _DP_CONSUME = consume


def dp_vote() -> int:
    return 0 if _DP_VOTE is None else int(_DP_VOTE())


def dp_consume(packed: Any) -> None:
    if _DP_CONSUME is not None:
        _DP_CONSUME(packed)


def register_ragged_extension(extension: Any) -> None:
    global _RAGGED_EXTENSION
    _RAGGED_EXTENSION = extension


def get_ragged_extension() -> Any:
    return _RAGGED_EXTENSION


def reset_runtime_extensions() -> None:
    """Clear registered runtime extension callbacks (for test/session teardown)."""
    global _DP_VOTE, _DP_CONSUME, _RAGGED_EXTENSION
    _WORKER_INIT_HOOKS.clear()
    _DP_VOTE = None
    _DP_CONSUME = None
    _RAGGED_EXTENSION = None
