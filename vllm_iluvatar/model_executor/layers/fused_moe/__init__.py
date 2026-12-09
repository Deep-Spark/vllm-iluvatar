# SPDX-License-Identifier: Apache-2.0


def linear_expert_range(
    num_experts: int, ep_size: int, ep_rank: int
) -> tuple[int, int]:
    """Return the local interval for vLLM's linear expert placement."""
    base, remainder = divmod(num_experts, ep_size)
    start = ep_rank * base + min(ep_rank, remainder)
    return start, start + base + int(ep_rank < remainder)
