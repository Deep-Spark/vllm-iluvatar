# SPDX-License-Identifier: Apache-2.0
"""Move complete CQ Target experts at full decode graph boundaries."""

import math
import time
from collections import deque
from dataclasses import dataclass

import numpy as np
import torch
import torch.distributed as dist
from vllm.logger import init_logger

logger = init_logger(__name__)


@dataclass(frozen=True)
class SwapPolicy:
    first_pairs: int = 4
    first_step: int = 24
    pairs: int = 2
    interval: int = 96
    imbalance: float = 1.08

    def __post_init__(self):
        if not 1 <= self.first_pairs <= 4 or not 1 <= self.pairs <= 4:
            raise ValueError("SwapPolicy first_pairs and pairs must be in [1, 4]")
        if min(self.first_step, self.interval) < 3:
            raise ValueError(
                "SwapPolicy first_step and interval need at least 3 replays"
            )
        if not math.isfinite(self.imbalance) or self.imbalance < 1:
            raise ValueError("SwapPolicy imbalance must be a finite ratio >= 1")


def swaps(
    samples,
    world,
    max_pairs,
    threshold,
    *,
    num_experts: int = 384,
    min_improve: float = 0.98,
):
    """Choose disjoint swaps using the predicted loads after each move."""
    if not 1 <= max_pairs <= 4:
        raise ValueError("Expected 1 to 4 pairs per layer")
    n = num_experts // world
    counts = np.stack(samples).reshape(len(samples), -1, world, n)
    # Approximate row traffic and 64-row GEMM tile work separately.
    cost = counts + 32 * ((counts + 63) // 64)
    loads = cost.sum(-1)
    for layer, avg in enumerate(cost.mean(0)):
        total = avg.sum(1)
        used = np.zeros((world, n), dtype=bool)
        for _ in range(max_pairs):
            a, b = int(total.argmax()), int(total.argmin())
            if total[a] < threshold * total.mean():
                break
            delta = avg[a, :, None] - avg[b, None, :]
            error = np.abs(delta - (total[a] - total[b]) / 2)
            error[used[a], :] = np.inf
            error[:, used[b]] = np.inf
            i, j = divmod(int(error.argmin()), n)
            d = cost[:, layer, a, i] - cost[:, layer, b, j]
            x, y = loads[:, layer, a], loads[:, layer, b]
            # Both ranks must improve on the old maximum in every sample.
            if not np.all(np.maximum(x - d, y + d) < min_improve * x):
                break
            yield layer, a * n + i, b * n + j
            used[a, i] = used[b, j] = True
            x -= d
            y += d
            total[a] -= delta[i, j]
            total[b] += delta[i, j]


def batches(plan, n):
    """No rank sends more than one panel per all-gather."""
    groups = []
    for layer, src, dst in plan:
        a, b = src // n, dst // n
        for group in groups:
            if a not in group and b not in group:
                break
        else:
            group = {}
            groups.append(group)
        group[a] = (layer, src % n, b)
        group[b] = (layer, dst % n, a)
    return groups


def gate_rows(runner, *, num_experts: int = 384):
    tensors = [runner.gate.weight, runner.router.e_score_correction_bias]
    visual = getattr(runner.router, "bias_vl", None)
    if visual is not None:
        tensors.append(visual)
    if (
        runner.router._hash_indices_table is not None
        or any(x.shape[0] != num_experts or not x.is_contiguous() for x in tensors)
        or len({x.data_ptr() for x in tensors}) != len(tensors)
    ):
        raise ValueError("unsupported gate for expert swaps")
    return tensors


def panels(runner):
    layer = runner.routed_experts
    return [
        x.view(layer.local_num_experts, -1).view(torch.int32)
        for x in (
            layer.w13_weight,
            layer.w13_weight_scale,
            layer.w2_weight,
            layer.w2_weight_scale,
        )
    ]


def _aligned_comm(world, rank):
    from vllm.distributed import get_ep_group

    device_comm = getattr(get_ep_group(), "device_communicator", None)
    comm = getattr(device_comm, "pynccl_comm", None)
    if comm and not comm.disabled and comm.rank == rank and comm.world_size == world:
        return comm
    return None


def can_swap(group, eligible: bool = True):
    """Choose the automatic policy collectively before allocating any panels."""
    ready = (
        bool(eligible)
        and _aligned_comm(group.world_size, group.rank_in_group) is not None
    )
    agreed = torch.tensor([int(ready)], device="cpu")
    dist.all_reduce(agreed, op=dist.ReduceOp.MIN, group=group.cpu_group)
    return bool(agreed.item())


class SwapBalancer:
    def __init__(self, group, device, words, *, policy: SwapPolicy | None = None):
        self.pg = group.cpu_group
        self.world = group.world_size
        self.rank = group.rank_in_group
        self.n = 384 // self.world
        self.draft_n = 128 // self.world
        self.policy = policy if policy is not None else SwapPolicy()
        self.layouts = {}
        self.draft_layouts = {}
        self.accept_captures = True
        self.steps = 0
        self.last_rows = 0
        self.first = True
        self.history = []
        self._schedule(self.policy.first_step)
        self.draft_steps = 0
        self.draft_last_rows = 0
        self.draft_first = True
        self.draft_history = []
        self._schedule_draft(self.policy.first_step)
        # Use one packed panel for sending, plus one per rank for all-gather.
        self.stage = torch.empty(
            (1 + self.world, words),
            dtype=torch.int32,
            device=device,
        )

    def _schedule(self, delay):
        self.due = self.steps + delay
        self.stride = min(8, (delay - 1) // 2)
        self.history.clear()

    def _schedule_draft(self, delay):
        self.draft_due = self.draft_steps + delay
        self.draft_stride = min(8, (delay - 1) // 2)
        self.draft_history.clear()

    def capture(self, rows, runner, layout):
        # Track C64 and larger. Only retain the last capture of each graph.
        if self.accept_captures and rows * self.world >= 64 * 6:
            self.layouts.setdefault(rows, deque(maxlen=40)).append((runner, layout))

    def capture_draft(self, rows, runner, layout):
        # Track Draft C64 and larger (3 MoE layers, 128 global experts).
        if self.accept_captures and rows * self.world >= 64 * 5:
            self.draft_layouts.setdefault(rows, deque(maxlen=3)).append(
                (runner, layout)
            )

    def install(self, manager):
        self.comm = _aligned_comm(self.world, self.rank)
        if self.comm is None or not self.layouts or manager is None:
            raise RuntimeError(
                "Expert swaps require aligned EP/DP ranks and Target graphs"
            )
        signature = (
            self.policy,
            {
                t: [
                    (r.routed_experts.layer_name, tuple(span.shape))
                    for r, span in entries
                ]
                for t, entries in self.layouts.items()
            },
        )
        self._agree(signature)
        order = None
        for entries in self.layouts.values():
            names = [r.routed_experts.layer_name for r, _ in entries]
            if len(set(names)) != 40 or (order is not None and names != order):
                raise RuntimeError("Incomplete or inconsistent Target graph capture")
            order = names
            for runner, span in entries:
                gate_rows(runner)
                layer = runner.routed_experts
                if (
                    span.shape != (self.n, 2)
                    or layer.local_num_experts != self.n
                    or getattr(layer, "_eplb_meta", None) is not None
                    or sum(p.size(1) for p in panels(runner)) != self.stage.size(1)
                ):
                    raise RuntimeError(
                        "Unsupported expert panels or active Target replicas"
                    )
        if self.rank == 0:
            logger.info(
                "EP%d swap shapes %s %s stage bytes %d",
                self.world,
                sorted(self.layouts),
                self.policy,
                self.stage.numel() * self.stage.element_size(),
            )
        orig = manager.run_fullgraph
        override = vars(manager).get("run_fullgraph")

        def replay(desc):
            result = orig(desc)
            if getattr(desc, "uniform_token_count", None) is not None:
                self.update(int(desc.num_tokens))
            return result

        manager.run_fullgraph = replay
        return manager, replay, override

    def install_draft(self, manager):
        ready = (
            self.comm is not None
            and manager is not None
            and bool(self.draft_layouts)
            and all(
                len({r.routed_experts.layer_name for r, _ in entries}) == 3
                and all(
                    span.shape == (self.draft_n, 2)
                    and r.routed_experts.local_num_experts == self.draft_n
                    and getattr(r.routed_experts, "_eplb_meta", None) is None
                    and sum(p.size(1) for p in panels(r)) == self.stage.size(1)
                    for r, span in entries
                )
                for entries in self.draft_layouts.values()
            )
        )
        if ready:
            try:
                order = None
                for entries in self.draft_layouts.values():
                    names = [r.routed_experts.layer_name for r, _ in entries]
                    if order is not None and names != order:
                        ready = False
                        break
                    order = names
                    for runner, _ in entries:
                        gate_rows(runner, num_experts=128)
            except ValueError:
                ready = False
        signature = (
            (
                self.policy,
                {
                    t: [
                        (r.routed_experts.layer_name, tuple(span.shape))
                        for r, span in entries
                    ]
                    for t, entries in self.draft_layouts.items()
                },
            )
            if ready
            else None
        )
        agreed = [None] * self.world
        dist.all_gather_object(agreed, signature, group=self.pg)
        if any(item is None or item != agreed[0] for item in agreed):
            self.draft_layouts.clear()
            return None
        if self.rank == 0:
            logger.info(
                "EP%d draft swap shapes %s %s",
                self.world,
                sorted(self.draft_layouts),
                self.policy,
            )
        orig = manager.run_fullgraph
        override = vars(manager).get("run_fullgraph")

        def replay(desc):
            result = orig(desc)
            if (
                getattr(manager, "_capture_mem_samples", None) is None
                and getattr(manager, "_graphs_captured", False)
                and not torch.cuda.is_current_stream_capturing()
            ):
                self.update_draft(int(desc.num_tokens))
            return result

        manager.run_fullgraph = replay
        return manager, replay, override

    def _agree(self, value):
        agreed = [None] * self.world
        dist.all_gather_object(agreed, value, group=self.pg)
        if any(item != value for item in agreed):
            raise RuntimeError(
                "Inconsistent expert swap configuration or plan across ranks"
            )

    @torch.inference_mode()
    def update(self, rows):
        if rows not in self.layouts:
            return
        if rows != self.last_rows:
            self.last_rows = rows
            self.history.clear()
        self.steps += 1
        # Sample three evenly spaced replays ending exactly on the requested step.
        # A shape change can delay evaluation until three new samples are ready.
        if (
            self.steps < self.due - 2 * self.stride
            or (self.steps - self.due) % self.stride
        ):
            return
        start = time.monotonic()
        entries = self.layouts[rows]
        span = torch.stack([s for _, s in entries]).cpu()
        self.history.append(span[:, :, 1] - span[:, :, 0])
        if len(self.history) < 3:
            return
        data = torch.stack(self.history)
        self._schedule(self.policy.interval)
        values = [torch.empty_like(data) for _ in range(self.world)]
        dist.all_gather(values, data, group=self.pg)
        hist = torch.cat(values, dim=-1).numpy()
        expected = 6 * self.world * rows
        if np.any(hist < 0) or np.any(hist.sum(-1) > expected):
            raise RuntimeError("Inconsistent Target slot counts")
        if np.any(hist.sum(-1) < int(0.9 * expected)):
            # Skip heavily padded warmup/drain batches while still balancing
            # near-full concurrencies (e.g. non-multiple-of-8 DP batches).
            return
        limit = self.policy.first_pairs if self.first else self.policy.pairs
        self.first = False
        threshold = (
            self.policy.imbalance
            if rows * self.world >= 128 * 6
            else max(self.policy.imbalance, 1.15)
        )
        plan = list(swaps(hist, self.world, limit, threshold))
        self._agree(plan)
        groups = batches(plan, self.n)
        planned = time.monotonic()
        if plan:
            self.exchange(entries, groups, plan)
        end = time.monotonic()
        if self.rank == 0:
            logger.info(
                "EP%d swaps step=%d rows=%d pairs=%d rounds=%d start=%.6f end=%.6f exchange_ms=%.3f",
                self.world,
                self.steps,
                rows,
                len(plan),
                len(groups),
                start,
                end,
                (end - planned) * 1000,
            )

    @torch.inference_mode()
    def update_draft(self, rows):
        if rows not in self.draft_layouts:
            return
        if rows != self.draft_last_rows:
            self.draft_last_rows = rows
            self.draft_history.clear()
        self.draft_steps += 1
        if (
            self.draft_steps < self.draft_due - 2 * self.draft_stride
            or (self.draft_steps - self.draft_due) % self.draft_stride
        ):
            return
        start = time.monotonic()
        entries = self.draft_layouts[rows]
        span = torch.stack([s for _, s in entries]).cpu()
        self.draft_history.append(span[:, :, 1] - span[:, :, 0])
        if len(self.draft_history) < 3:
            return
        data = torch.stack(self.draft_history)
        self._schedule_draft(self.policy.interval)
        values = [torch.empty_like(data) for _ in range(self.world)]
        dist.all_gather(values, data, group=self.pg)
        hist = torch.cat(values, dim=-1).numpy()
        expected = 3 * self.world * rows
        if np.any(hist < 0) or np.any(hist.sum(-1) > expected):
            raise RuntimeError("Inconsistent Draft slot counts")
        if np.any(hist.sum(-1) < int(0.9 * expected)):
            return
        limit = self.policy.first_pairs if self.draft_first else self.policy.pairs
        self.draft_first = False
        plan = list(
            swaps(hist, self.world, limit, self.policy.imbalance, num_experts=128)
        )
        self._agree(plan)
        if not plan:
            # Back off once Draft's 3 layers converge to avoid idle .cpu() syncs.
            self._schedule_draft(2 * self.policy.interval)
        groups = batches(plan, self.draft_n)
        planned = time.monotonic()
        if plan:
            self.exchange(entries, groups, plan, num_experts=128)
        end = time.monotonic()
        if self.rank == 0:
            logger.info(
                "EP%d draft swaps step=%d rows=%d pairs=%d rounds=%d start=%.6f end=%.6f exchange_ms=%.3f",
                self.world,
                self.draft_steps,
                rows,
                len(plan),
                len(groups),
                start,
                end,
                (end - planned) * 1000,
            )

    def exchange(self, entries, groups, plan, *, num_experts: int = 384):
        stage, recv = self.stage[0], self.stage[1:]
        stream = torch.cuda.current_stream()
        for group in groups:
            local = group.get(self.rank)
            if local:
                li, slot, _ = local
                params = panels(entries[li][0])
                pieces = stage.split([x.size(1) for x in params])
                for x, buf in zip(params, pieces):
                    buf.copy_(x[slot])
            else:
                stage.zero_()
            self.comm.all_gather(recv, stage, stream=stream)
            for src, (li, _, peer) in group.items():
                if peer != self.rank:
                    continue
                _, dst, _ = group[peer]
                params = panels(entries[li][0])
                source = recv[src].split([x.size(1) for x in params])
                for x, buf in zip(params, source):
                    x[dst].copy_(buf)
        # Replicate the same permutation in every gate. Keep captured tensor
        # addresses stable and publish only after all the new panels are visible.
        for li, i, j in plan:
            for x in gate_rows(entries[li][0], num_experts=num_experts):
                tmp = x[i : i + 1].clone()
                x[i : i + 1].copy_(x[j : j + 1])
                x[j : j + 1].copy_(tmp)
        stream.synchronize()
        dist.barrier(group=self.pg)
