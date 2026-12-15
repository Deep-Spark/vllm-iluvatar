# SPDX-License-Identifier: Apache-2.0
from __future__ import annotations


def linear_expert_range(
    num_experts: int, ep_size: int, ep_rank: int
) -> tuple[int, int]:
    """Return the local ``[start, end)`` interval for vLLM's linear expert placement."""
    if num_experts < 0:
        raise ValueError(f"num_experts must be non-negative, got {num_experts}")
    if ep_size <= 0:
        raise ValueError(f"ep_size must be positive, got {ep_size}")
    if not 0 <= ep_rank < ep_size:
        raise ValueError(f"ep_rank must be in [0, {ep_size}), got {ep_rank}")
    base, remainder = divmod(num_experts, ep_size)
    start = ep_rank * base + min(ep_rank, remainder)
    return start, start + base + int(ep_rank < remainder)


def local_expert_range(
    num_experts: int,
    local_num_experts: int,
    ep_rank: int,
    ep_size: int | None = None,
) -> tuple[int, int]:
    """Return the local ``[start, end)`` expert interval for linear EP placement.

    Uses :func:`linear_expert_range` whenever ``ep_size`` is a positive int
    (all production ``FusedMoEConfig`` / ``GroupCoordinator`` instances), and
    falls back to the uniform stride ``ep_rank * local_num_experts`` only for
    minimal unit-test stubs that omit ``ep_size``.
    """
    if isinstance(ep_size, int) and not isinstance(ep_size, bool) and ep_size > 0:
        return linear_expert_range(num_experts, ep_size, ep_rank)
    start = ep_rank * local_num_experts
    return start, min(start + local_num_experts, num_experts)
