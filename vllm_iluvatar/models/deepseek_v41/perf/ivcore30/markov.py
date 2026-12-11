# SPDX-License-Identifier: Apache-2.0
"""Greedy and exact-bounded BF16 DSpark Markov sampling on a replicated vocabulary."""

from __future__ import annotations

import torch
from dsv41_kernels.ivcore30 import dspark


class GreedyMarkov:
    @classmethod
    def prepare(cls, speculator, model):
        from vllm.distributed import get_tensor_model_parallel_world_size

        from vllm_iluvatar.ilu_util.arch import is_ivcore30
        from vllm_iluvatar.models.deepseek_v41.dspark import IluDSparkV41DraftModel

        if (
            not is_ivcore30()
            or not isinstance(model, IluDSparkV41DraftModel)
            or get_tensor_model_parallel_world_size() != 1
            or speculator._draft_topk is not None
            or speculator.draft_logits is not None
            or speculator.use_confidence_head
            or getattr(speculator, "use_acceptance_estimator", False)
            or speculator.vllm_config.parallel_config.use_ubatching
            or not speculator.use_local_argmax_reduction
            or model.draft_id_to_target_id is not None
            or speculator.vllm_config.lora_config is not None
        ):
            return None
        processor = model.logits_processor
        if (
            processor.head_dtype not in (None, torch.bfloat16)
            or processor.scale != 1
            or processor.soft_cap is not None
        ):
            return None
        head = model.model.markov_head
        embed = head.markov_w1.weight
        weight = head.markov_w2.weight
        start, padding = model.get_draft_vocab_shard()
        if (
            start
            or padding
            or weight.shape != (129280, 256)
            or embed.shape != weight.shape
            or weight.dtype != torch.bfloat16
            or embed.dtype != weight.dtype
            or not embed.is_contiguous()
            or not weight.is_contiguous()
            or not weight.is_cuda
            or embed.device != weight.device
            or speculator.draft_tokens.dtype != torch.int64
            or getattr(head.markov_w2, "bias", None) is not None
        ):
            return None
        return cls(weight, embed)

    def __init__(self, weight: torch.Tensor, embed: torch.Tensor):
        self.embed = embed
        vocab, depth = weight.shape
        self.weight = dspark.pack_markov_weight(weight)
        self.ids = torch.empty(16, dtype=torch.int64, device=embed.device)
        self.partial = torch.empty(
            (16, vocab // 64), dtype=torch.int32, device=embed.device
        )
        self.fragments = torch.empty(depth * 8, dtype=torch.int32, device=embed.device)

    @torch.inference_mode()
    def refresh(self, weight: torch.Tensor, embed: torch.Tensor) -> None:
        if self.embed.data_ptr() != embed.data_ptr():
            self.embed.copy_(embed)
        self.weight.copy_(dspark.pack_markov_weight(weight))

    def sample(self, speculator, logits: torch.Tensor, rows: int) -> bool:
        steps = speculator.num_speculative_steps
        vocab = self.embed.shape[0]
        if (
            not 0 < rows <= 16
            or logits.dtype != self.embed.dtype
            or logits.device != self.embed.device
            or logits.shape != (rows, steps, vocab)
            or logits.stride(2) != 1
            or logits.stride(0) * rows * 2 > 2**32
            or speculator.draft_tokens.stride(0) * rows * 8 > 2**32
            or speculator.draft_tokens.stride(1) != 1
        ):
            return False
        ids = self.ids[:rows]
        ids.copy_(speculator.input_buffers.input_ids[speculator._anchor_idx[:rows]])
        dst = speculator.draft_tokens[:rows]
        for i in range(steps):
            dspark.markov_step(
                self.embed,
                self.weight,
                logits[:, i],
                ids,
                dst[:, i],
                self.fragments,
                self.partial,
                rows,
                vocab,
            )
        return True


class BoundedGreedyMarkov:
    @classmethod
    def prepare(cls, speculator, model):
        dense = GreedyMarkov.prepare(speculator, model)
        steps = speculator.num_speculative_steps
        if (
            dense is None
            or steps != 5
            or model.model.markov_head.markov_w2.weight.data_ptr() % 4 != 0
        ):
            return dense
        weight = model.model.markov_head.markov_w2.weight
        if not cls._can_bound(weight, dense.embed):
            return dense
        return cls(dense, weight, model.markov_bias_local, steps)

    @staticmethod
    def _can_bound(weight, embed) -> bool:
        max_embed = embed.abs().amax().item()
        max_weight = weight.abs().amax().item()
        return (
            max_embed * max_weight * weight.shape[1]
            <= torch.finfo(torch.bfloat16).max / 2
        )

    @torch.inference_mode()
    def __init__(
        self,
        dense: GreedyMarkov,
        original_weight: torch.Tensor,
        project,
        steps: int = 5,
    ):
        if steps != 5:
            raise ValueError(f"BoundedGreedyMarkov requires steps == 5, got {steps}")
        self.steps = steps
        self.rows = dense.ids.numel()
        self.vocab = original_weight.shape[0]
        self.dense = dense
        self.original = original_weight
        vocab, _ = original_weight.shape
        width = 64
        tiles = vocab // 64
        groups = (tiles + 15) // 16
        device = original_weight.device
        self.entries = torch.empty((vocab, width), dtype=torch.int32, device=device)
        self.upper = torch.empty((vocab, groups), dtype=torch.uint8, device=device)
        self.omitted = torch.empty(vocab, dtype=torch.bfloat16, device=device)
        self._refresh_bounds(project)
        self.tiles = torch.empty(
            (self.rows, steps, tiles), dtype=torch.int32, device=device
        )
        self.seeds = torch.empty(
            (self.rows, steps, 16), dtype=torch.int32, device=device
        )
        self.floor = torch.empty(
            max(32, 2 * self.rows), dtype=torch.int64, device=device
        )

    @torch.inference_mode()
    def refresh(self, weight, embed, project) -> GreedyMarkov | BoundedGreedyMarkov:
        self.dense.refresh(weight, embed)
        if not self._can_bound(weight, embed):
            return self.dense
        if self.original.data_ptr() != weight.data_ptr():
            self.original.copy_(weight)
        self._refresh_bounds(project)
        return self

    def _refresh_bounds(self, project) -> None:
        vocab, width = self.entries.shape
        groups = self.upper.shape[1]
        for start in range(0, vocab, self.rows):
            row_slice = slice(start, start + self.rows)
            bias = project(self.dense.embed[row_slice])
            values, indices = bias.topk(width + 1)
            listed = indices[:, :-1]
            self.entries[row_slice].copy_(listed)
            self.omitted[row_slice].copy_(values[:, -1])
            remaining = bias.scatter(1, listed, -float("inf"))
            padded = torch.nn.functional.pad(
                remaining, (0, groups * 1024 - vocab), value=-float("inf")
            )
            upper = padded.view(-1, groups, 1024).amax(-1)
            # Codes 0..254 represent exact multiples of 1/8 rounded upward. 255 means +infinity.
            self.upper[row_slice].copy_(upper.float().mul_(8).ceil_().clamp_(0, 255))

    @staticmethod
    def _can_fast_gather(
        input_ids: torch.Tensor,
        anchor_idx: torch.Tensor,
        rows: int | None = None,
        device: torch.device | None = None,
    ) -> bool:
        return (
            input_ids.is_cuda
            and anchor_idx.is_cuda
            and input_ids.device == anchor_idx.device
            and (device is None or input_ids.device == device)
            and input_ids.is_contiguous()
            and anchor_idx.is_contiguous()
            and input_ids.dtype in (torch.int32, torch.int64)
            and anchor_idx.dtype in (torch.int64, torch.int32)
            and input_ids.numel() <= (2**32 - 1)
            and (rows is None or anchor_idx.numel() >= rows)
        )

    def _copy_anchor_ids(self, input_ids, anchor_idx, ids, rows: int) -> bool:
        if self._can_fast_gather(input_ids, anchor_idx, rows, self.original.device):
            dspark.sparse_gather_ids(input_ids, anchor_idx, ids, rows)
            return True
        ids.copy_(input_ids[anchor_idx])
        return False

    def run(self, logits, ids, dst, rows=None, input_ids=None, anchor_idx=None) -> None:
        if rows is None:
            rows = logits.shape[0]
        if self.steps == 5:
            dspark.sparse_run_5steps(
                self.dense.embed,
                self.dense.weight,
                self.original,
                logits,
                ids,
                dst,
                self.dense.fragments,
                self.dense.partial,
                self.tiles,
                self.seeds,
                self.entries,
                self.upper,
                self.omitted,
                self.floor,
                input_ids,
                anchor_idx,
                rows,
            )
            return
        dspark.sparse_prepare(logits, self.tiles, self.seeds, rows)
        for pos in range(self.steps):
            dspark.sparse_step_ids(
                self.dense.embed,
                self.dense.weight,
                self.original,
                logits[:, pos],
                ids,
                dst[:, pos],
                self.dense.fragments,
                self.dense.partial,
                self.tiles[:, pos],
                self.seeds[:, pos],
                self.entries,
                self.upper,
                self.omitted,
                self.floor,
                rows,
            )

    def _run_with_gather(
        self, logits, ids, dst, rows: int, input_ids, anchor_idx
    ) -> bool:
        if self.steps == 5 and self._can_fast_gather(
            input_ids, anchor_idx, rows, self.original.device
        ):
            self.run(logits, ids, dst, rows, input_ids, anchor_idx)
            return True
        fast_gather = self._copy_anchor_ids(input_ids, anchor_idx, ids, rows)
        self.run(logits, ids, dst, rows)
        return fast_gather

    def sample(self, speculator, logits: torch.Tensor, rows: int) -> bool:
        if (
            self.steps != 5
            or not (0 < rows <= min(16, self.rows))
            or logits.shape != (rows, self.steps, self.vocab)
            or not logits.is_contiguous()
            or logits.dtype != self.original.dtype
            or logits.device != self.original.device
            or logits.data_ptr() % 4 != 0
            or self.original.data_ptr() % 4 != 0
            or speculator.draft_tokens.stride() != (self.steps, 1)
        ):
            return self.dense.sample(speculator, logits, rows)
        ids = self.dense.ids[:rows]
        dst = speculator.draft_tokens[:rows]
        input_ids = speculator.input_buffers.input_ids
        anchor_idx = speculator._anchor_idx[:rows]
        self._run_with_gather(logits, ids, dst, rows, input_ids, anchor_idx)
        return True
