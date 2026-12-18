# SPDX-License-Identifier: Apache-2.0
"""Pipeline-parallel stage planning for GLM-5.4 Looped Transformers.

GLM-5.4 executes ``prelude_layers`` once, repeats ``loop_layers`` for
``cycles`` passes with per-cycle damping gates, and finishes with
``coda_layers``.  To avoid duplicating the 28-layer loop weights across
pipeline stages, ``GlmLoopPPPlan`` partitions the *physical* layers across
PP ranks while keeping region boundaries aligned with stage boundaries when
the loop spans multiple ranks:

* Prelude stages (e.g. ranks 0..4 on PP16): single forward pass.
* Loop stages (e.g. ranks 5..10 on PP16): execute Cycle 0 (forwarding
  through the loop sub-ring and looping back ``last_loop_rank ->
  first_loop_rank``), then execute Cycle 1 and exit ``last_loop_rank ->
  first_coda_rank``.  ``first_loop_rank`` owns ``loop_damp_gates``; the
  final cycle relays ``(cycle_input, beta)`` to ``last_loop_rank`` so exit
  damping runs before handing off to Coda.
* Coda stages (e.g. ranks 11..15 on PP16): single forward pass.

When a stage boundary cuts inside a shared-indexer group (i.e. the first
physical layer on rank ``r`` has ``indexer_types[p] != "full"``), the
outgoing rank relays its latest ``topk_indices`` buffer in
``IntermediateTensors`` on Cycle 0.  Inside a multi-stage loop, Cycle 0
stores the received anchor into ``retained_buffers[anchor]`` so later
cycles reuse it locally without extra communication.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

from .layout import GlmLoopLayout


def _split_range(start: int, length: int, num_stages: int) -> list[tuple[int, int]]:
    if num_stages <= 0:
        return []
    if num_stages > length:
        raise ValueError(
            f"Cannot split {length} physical layers across {num_stages} PP stages."
        )
    base, rem = divmod(length, num_stages)
    ranges: list[tuple[int, int]] = []
    cur = start
    for idx in range(num_stages):
        cnt = base + (1 if idx < rem else 0)
        ranges.append((cur, cur + cnt))
        cur += cnt
    return ranges


def compute_glm_loop_pp_partition(
    layout: GlmLoopLayout,
    pp_size: int,
    partition_str: str | None = None,
) -> tuple[tuple[int, int], ...]:
    """Return ``(start_physical, end_physical)`` for each PP rank."""
    if pp_size < 1:
        raise ValueError(f"Invalid pipeline_parallel_size={pp_size}")
    if pp_size == 1:
        return ((0, layout.physical_layers),)

    if partition_str:
        counts = [int(x.strip()) for x in partition_str.split(",") if x.strip()]
        if len(counts) != pp_size:
            raise ValueError(
                f"VLLM_PP_LAYER_PARTITION has {len(counts)} entries, "
                f"expected pp_size={pp_size}."
            )
        if any(c <= 0 for c in counts) or sum(counts) != layout.physical_layers:
            raise ValueError(
                f"VLLM_PP_LAYER_PARTITION={partition_str!r} must contain positive "
                f"counts summing to physical_layers={layout.physical_layers}, "
                f"got sum={sum(counts)}."
            )
        ranges: list[tuple[int, int]] = []
        cur = 0
        for c in counts:
            ranges.append((cur, cur + c))
            cur += c
        _validate_region_alignment(layout, ranges)
        return tuple(ranges)

    if pp_size > layout.physical_layers:
        raise ValueError(
            f"pipeline_parallel_size={pp_size} exceeds physical_layers="
            f"{layout.physical_layers}."
        )

    # For PP=2, keep the entire loop on one side so no loopback is needed.
    if pp_size == 2:
        if layout.prelude_layers > 0 and layout.coda_layers > 0:
            if layout.prelude_layers + layout.loop_layers <= (
                layout.loop_layers + layout.coda_layers
            ):
                cut = layout.first_loop_end
            else:
                cut = layout.prelude_layers
            return ((0, cut), (cut, layout.physical_layers))
        if layout.prelude_layers > 0:
            return (
                (0, layout.prelude_layers),
                (layout.prelude_layers, layout.physical_layers),
            )
        if layout.coda_layers > 0:
            return (
                (0, layout.first_loop_end),
                (layout.first_loop_end, layout.physical_layers),
            )
        return tuple(_split_range(0, layout.physical_layers, 2))

    # General PP >= 3: allocate stages across non-empty (prelude, loop, coda)
    # regions proportionally to physical layer counts so region boundaries always
    # align with stage boundaries.
    region_specs = [
        ("prelude", 0, layout.prelude_layers),
        ("loop", layout.prelude_layers, layout.loop_layers),
        ("coda", layout.first_loop_end, layout.coda_layers),
    ]
    non_empty = [spec for spec in region_specs if spec[2] > 0]
    if pp_size < len(non_empty):
        raise ValueError(
            f"pp_size={pp_size} is smaller than active loop regions ({len(non_empty)})."
        )

    stages = {name: 1 for name, _, _ in non_empty}
    remaining = pp_size - len(non_empty)
    while remaining > 0:
        # Pick the region with highest layers-per-stage that still has capacity;
        # break ties in favor of the loop region (executed multiple cycles).
        best_name = max(
            (name for name, _, length in non_empty if stages[name] < length),
            key=lambda n: (
                dict((nm, ln) for nm, _, ln in non_empty)[n] / stages[n],
                1 if n == "loop" else 0,
            ),
        )
        stages[best_name] += 1
        remaining -= 1

    ranges = []
    for name, start, length in non_empty:
        ranges.extend(_split_range(start, length, stages[name]))
    _validate_region_alignment(layout, ranges)
    return tuple(ranges)


def _validate_region_alignment(
    layout: GlmLoopLayout, ranges: Sequence[tuple[int, int]]
) -> None:
    loop_start = layout.prelude_layers
    loop_end = layout.first_loop_end
    touching = [
        rank for rank, (s, e) in enumerate(ranges) if s < loop_end and e > loop_start
    ]
    if len(touching) <= 1:
        return
    first_r, last_r = touching[0], touching[-1]
    # Allow first_loop_rank to hold leading prelude layers (start <= loop_start)
    # and last_loop_rank to hold trailing coda layers (end >= loop_end), e.g.,
    # balanced PP=2 cuts like "42,36" or "38,40" on 78-layer GLM-5.4.
    # Interior loop stages must lie strictly inside [loop_start, loop_end).
    if ranges[first_r][0] > loop_start or ranges[last_r][1] < loop_end:
        raise ValueError(
            "When GLM-Loop spans multiple PP stages, touching stages must cover "
            f"[{loop_start}, {loop_end}); got "
            f"{[(r, ranges[r]) for r in touching]}."
        )
    for r in touching[1:-1]:
        s, e = ranges[r]
        if s < loop_start or e > loop_end:
            raise ValueError(
                f"Interior loop stage rank {r} ({s}, {e}) must lie strictly "
                f"inside [{loop_start}, {loop_end})."
            )


def format_glm_loop_pp_split(
    layout: GlmLoopLayout,
    pp_size: int,
    partition_str: str | None = None,
) -> str:
    ranges = compute_glm_loop_pp_partition(layout, pp_size, partition_str)
    return ",".join(str(e - s) for s, e in ranges)


@dataclass(frozen=True)
class GlmLoopPPPlan:
    pp_rank: int
    pp_size: int
    stage_ranges: tuple[tuple[int, int], ...]
    start_physical: int
    end_physical: int
    first_loop_rank: int
    last_loop_rank: int
    recvs_topk: bool
    sends_topk: bool
    entry_anchor: int | None
    exit_anchor: int | None
    cycle0_slots: tuple[int, ...]
    owned_slots: tuple[int, ...]
    layout: GlmLoopLayout
    prelude_slots: tuple[int, ...] = ()
    coda_slots: tuple[int, ...] = ()

    @property
    def is_first_rank(self) -> bool:
        return self.pp_rank == 0

    @property
    def is_last_rank(self) -> bool:
        return self.pp_rank == self.pp_size - 1

    @property
    def in_multi_stage_loop(self) -> bool:
        return (
            self.first_loop_rank < self.last_loop_rank
            and self.first_loop_rank <= self.pp_rank <= self.last_loop_rank
        )

    @property
    def is_first_loop_rank(self) -> bool:
        return self.pp_rank == self.first_loop_rank

    @property
    def is_last_loop_rank(self) -> bool:
        return self.pp_rank == self.last_loop_rank

    @property
    def owns_loop_gates(self) -> bool:
        return self.pp_rank == self.first_loop_rank

    def later_cycle_slots(self, cycle: int) -> tuple[int, ...]:
        assert 1 <= cycle < self.layout.cycles
        loop_p_start = max(self.start_physical, self.layout.prelude_layers)
        loop_p_end = min(self.end_physical, self.layout.first_loop_end)
        return tuple(
            p + cycle * self.layout.loop_layers for p in range(loop_p_start, loop_p_end)
        )


def build_glm_loop_pp_plan(
    layout: GlmLoopLayout,
    indexer_types: Sequence[str],
    pp_rank: int,
    pp_size: int,
    partition_str: str | None = None,
) -> GlmLoopPPPlan:
    stage_ranges = compute_glm_loop_pp_partition(layout, pp_size, partition_str)
    start_p, end_p = stage_ranges[pp_rank]

    loop_start = layout.prelude_layers
    loop_end = layout.first_loop_end
    touching = [
        r for r, (s, e) in enumerate(stage_ranges) if s < loop_end and e > loop_start
    ]
    first_loop_rank = touching[0]
    last_loop_rank = touching[-1]

    anchors = layout.index_anchors(list(indexer_types))
    recvs_topk = pp_rank > 0 and indexer_types[start_p] != "full"
    sends_topk = (pp_rank + 1 < pp_size) and indexer_types[end_p] != "full"
    entry_anchor = anchors[layout.physical_to_slots(start_p)[0]] if recvs_topk else None
    exit_anchor = (
        anchors[layout.physical_to_slots(end_p - 1)[0]] if sends_topk else None
    )

    in_multi_loop = (
        first_loop_rank < last_loop_rank
        and first_loop_rank <= pp_rank <= last_loop_rank
    )
    if in_multi_loop:
        prelude_slots = tuple(
            layout.physical_to_slots(p)[0]
            for p in range(start_p, min(end_p, loop_start))
        )
        cycle0_slots = tuple(
            layout.physical_to_slots(p)[0]
            for p in range(max(start_p, loop_start), min(end_p, loop_end))
        )
        coda_slots = tuple(
            layout.physical_to_slots(p)[0] for p in range(max(start_p, loop_end), end_p)
        )
    else:
        prelude_slots = ()
        cycle0_slots = tuple(
            layout.physical_to_slots(p)[0] for p in range(start_p, end_p)
        )
        coda_slots = ()
    owned_set: set[int] = set()
    for p in range(start_p, end_p):
        owned_set.update(layout.physical_to_slots(p))
    owned_slots = tuple(sorted(owned_set))

    return GlmLoopPPPlan(
        pp_rank=pp_rank,
        pp_size=pp_size,
        stage_ranges=stage_ranges,
        start_physical=start_p,
        end_physical=end_p,
        first_loop_rank=first_loop_rank,
        last_loop_rank=last_loop_rank,
        recvs_topk=recvs_topk,
        sends_topk=sends_topk,
        entry_anchor=entry_anchor,
        exit_anchor=exit_anchor,
        cycle0_slots=cycle0_slots,
        owned_slots=owned_slots,
        layout=layout,
        prelude_slots=prelude_slots,
        coda_slots=coda_slots,
    )
