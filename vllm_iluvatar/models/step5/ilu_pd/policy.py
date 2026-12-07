# SPDX-License-Identifier: Apache-2.0
"""The supported Step5 wire geometry and bounded MTP replay contract.

These limits describe the qualified three-module, 512-token SWA algorithm.
Changing them requires a new state-validity proof and numerical qualification.
"""

from dataclasses import dataclass

PAGE_BYTES = 24 * 1024
ATTENTION_BLOCK = 16
ALIGNMENT = 768
WINDOW = 512
DRAFT_MODULES = 3
EXTRA_RETAINED = 3120
PRODUCER_REPLAY = EXTRA_RETAINED + 2 * ATTENTION_BLOCK
# Producer APC rounds its guarded hit down to the common alignment. Retain
# that extra unit as well as the consumer's wire replay history, so every
# published guarded checkpoint still owns a complete SWA window.
PRODUCER_RETAINED = PRODUCER_REPLAY + ALIGNMENT


@dataclass(frozen=True)
class IluReplayPlan:
    end: int
    resume: int
    invalid_before: int


def replay_plan(prompt_tokens: int, local_tokens: int) -> IluReplayPlan:
    """Choose a tail whose source SWA rows survive remote allocation."""
    if not 0 <= local_tokens < prompt_tokens:
        raise ValueError("Step5 replay requires a strictly shorter local prefix")
    if local_tokens % ALIGNMENT:
        raise ValueError("Step5 local prefix must be 768-token aligned")
    if local_tokens and prompt_tokens - local_tokens <= EXTRA_RETAINED:
        return IluReplayPlan(prompt_tokens, local_tokens, 0)

    boundary = prompt_checkpoint_boundary(prompt_tokens)
    warmup = DRAFT_MODULES * WINDOW + DRAFT_MODULES
    start = max(0, boundary - warmup) // ALIGNMENT * ALIGNMENT
    invalid = start + warmup if start else 0
    rounded_invalid = (invalid + ATTENTION_BLOCK - 1) // ATTENTION_BLOCK
    rounded_invalid *= ATTENTION_BLOCK
    if invalid and rounded_invalid > boundary - WINDOW:
        raise ValueError("Step5 replay has insufficient draft warmup history")
    if start and prompt_tokens - start > EXTRA_RETAINED:
        raise ValueError("Step5 replay exceeds retained source history")
    return IluReplayPlan(prompt_tokens, start, invalid)


def can_complete_local_tail(prompt_tokens: int, local_tokens: int) -> bool:
    """A native aligned hit certifies every cacheable target and draft group."""
    return (
        0 < local_tokens < prompt_tokens
        and local_tokens % ALIGNMENT == 0
        and prompt_tokens - local_tokens <= ALIGNMENT
    )


def checkpoint_prune_ranges(processed: int, prompt: int, length: int):
    """Keep one certified prompt window and the active MTP rollback window.

    The dropped Eagle tail makes the checkpoint one alignment unit below the
    finalized prompt. Never cross that checkpoint when retiring a moving gap:
    native retirement stops on an already-null page.
    """
    boundary = prompt_checkpoint_boundary(prompt)
    if not boundary:
        return None
    first = max(0, boundary - WINDOW) // ATTENTION_BLOCK
    last = boundary // ATTENTION_BLOCK + 1
    end = min(
        length, max(0, processed - WINDOW + 1 - (DRAFT_MODULES - 1)) // ATTENTION_BLOCK
    )
    return ([(last, end)] if end > last else []) + (
        [(0, min(first, end))] if min(first, end) else []
    )


def prompt_checkpoint_boundary(prompt: int) -> int:
    """Finalized MTP window boundary shared by publication and retention."""
    return (
        max(0, prompt - (DRAFT_MODULES - 1) - ATTENTION_BLOCK) // ALIGNMENT * ALIGNMENT
    )
