# SPDX-License-Identifier: Apache-2.0
"""Replicated dense vocabulary projection distributed over fixed DP subgroups.

Weights keep their checkpoint precision and original ownership. Each member
computes a vocabulary slice for the subgroup's inputs, then returns BF16/FP16
logits to their request owner. One worker stream serializes the shared staging
buffers. Process-group teardown belongs to the worker's distributed lifecycle.
"""

from __future__ import annotations

from contextlib import contextmanager, nullcontext
from contextvars import ContextVar
from datetime import timedelta
from functools import wraps
from inspect import Parameter, signature
from typing import Any

import ixformer.inference.functions as ixfops
import torch
import torch.distributed as dist
from vllm.distributed import get_dp_group, get_pp_group, get_tp_group
from vllm.logger import init_logger
from vllm.model_executor.layers.linear import UnquantizedLinearMethod
from vllm.model_executor.layers.logits_processor import LogitsProcessor
from vllm.model_executor.layers.vocab_parallel_embedding import (
    UnquantizedEmbeddingMethod,
)

from vllm_iluvatar.ilu_util.arch import is_ivcore30

logger = init_logger(__name__)
_active_projection: ContextVar[DPVocabController | None] = ContextVar(
    "ilu_dp_vocab_projection", default=None
)


def _valid_row_scales(scales, rows: int, device: torch.device) -> bool:
    return (
        isinstance(scales, torch.Tensor)
        and scales.shape == (rows,)
        and scales.dtype == torch.float32
        and scales.device == device
        and scales.is_contiguous()
    )


def _validate_projection_geometry(
    weight: torch.Tensor, capacity: int, world_size: int, group_size: int
) -> None:
    if (
        weight.ndim != 2
        or 0 in weight.shape
        or not weight.is_cuda
        or not weight.is_contiguous()
        or weight.dtype not in (torch.bfloat16, torch.float16)
    ):
        raise ValueError(
            "DP vocabulary projection requires a dense CUDA FP16/BF16 weight"
        )
    if capacity <= 0 or group_size <= 1 or world_size % group_size:
        raise ValueError("Vocabulary group size must divide the DP world size")
    if weight.shape[0] % group_size:
        raise ValueError("Vocabulary rows must divide evenly across the subgroup")


class DPVocabProjection:
    """Bounded collective buffers for a fixed, contiguous DP subgroup.

    All DP ranks must invoke each projection in the same phase order, including
    idle ranks. Local row counts may differ or be zero. All participants must
    select the same capacity from their shared CPU DP agreement; local tensor
    shapes never select a collective's extent. Maximum buffers remain allocated
    before KV profiling, including when a smaller packed prefix is used.
    """

    def __init__(
        self,
        weight: torch.Tensor,
        capacity: int,
        ranks: list[int],
        group_size: int,
        *,
        fp8_mtp: bool = False,
        use_ixf_linear_for_small_m: bool = False,
    ) -> None:
        _validate_projection_geometry(weight, capacity, len(ranks), group_size)
        self.fp8_mtp = fp8_mtp
        self.capacity = capacity
        self.use_ixf_linear_for_small_m = use_ixf_linear_for_small_m
        self.group_size = group_size
        self.vocab_size, self.hidden_size = weight.shape
        self.dtype, self.device = weight.dtype, weight.device
        self.shard_rows = self.vocab_size // group_size
        self.group = None
        rank = dist.get_rank()
        for begin in range(0, len(ranks), group_size):
            members = ranks[begin : begin + group_size]
            group = dist.new_group(
                members,
                backend="nccl",
                timeout=timedelta(seconds=90),
                # TP lanes have disjoint DP memberships. Unrelated lanes
                # must not join the creation of each other's subgroups.
                use_local_synchronization=len(ranks) != dist.get_world_size(),
            )
            if rank in members:
                # PyTorch can reorder the ranks passed to new_group.
                # Match the row order used by all_gather and all_to_all.
                self.group, self.group_rank = group, dist.get_rank(group)
        if self.group is None:
            raise ValueError("Worker is not a member of the configured DP ranks")
        options = dict(device=self.device, dtype=self.dtype)
        self.input = torch.zeros((capacity, self.hidden_size), **options)
        self.gathered = torch.empty(
            (group_size * capacity, self.hidden_size), **options
        )
        self.partial = torch.empty((group_size * capacity, self.shard_rows), **options)
        self.received = torch.empty_like(self.partial)
        self.dummy = torch.zeros((1, self.hidden_size), **options)

    def project(
        self,
        hidden: torch.Tensor,
        weight: torch.Tensor,
        capacity: int | None = None,
        *,
        weight_scale: torch.Tensor | None = None,
    ) -> torch.Tensor:
        capacity = self.capacity if capacity is None else capacity
        if type(capacity) is not int or not 0 < capacity <= self.capacity:
            raise ValueError("Vocabulary capacity exceeds its allocated extent")
        if (
            hidden.ndim != 2
            or hidden.shape[1] != self.hidden_size
            or hidden.shape[0] > capacity
            or hidden.dtype != self.dtype
            or hidden.device != self.device
        ):
            raise ValueError(
                "Hidden states exceed the configured vocabulary projection extent"
            )
        expected_dtype = self.dtype if weight_scale is None else torch.float8_e4m3fn
        if (
            tuple(weight.shape) != (self.vocab_size, self.hidden_size)
            or weight.dtype != expected_dtype
            or weight.device != self.device
            or not weight.is_contiguous()
        ):
            raise ValueError("Vocabulary weight geometry or precision changed")
        if weight_scale is not None and not _valid_row_scales(
            weight_scale, self.vocab_size, self.device
        ):
            raise ValueError("Expected one FP32 scale per vocabulary row")
        # Resolve the current parameter, rather than caching a weight pointer.
        shard = weight.narrow(0, self.group_rank * self.shard_rows, self.shard_rows)
        inputs, gathered = self.input, self.gathered
        partial, received = self.partial, self.received
        if capacity != self.capacity:
            # Pack the peer blocks with stride `capacity`, not the maximum
            # stride. Both collectives and GEMM consume this same prefix.
            inputs = inputs[:capacity]
            gathered = gathered[: self.group_size * capacity]
            partial = partial[: self.group_size * capacity]
            received = received[: self.group_size * capacity]
        inputs[: hidden.shape[0]].copy_(hidden)
        if hidden.shape[0] < capacity:
            inputs[hidden.shape[0] :].zero_()
        dist.all_gather_into_tensor(gathered, inputs, group=self.group)
        if weight_scale is not None:
            # The per-output-channel scales follow the same vocabulary shard.
            scale = weight_scale.narrow(
                0, self.group_rank * self.shard_rows, self.shard_rows
            )
            quantized, scales = ixfops.fp8_per_token_dynamic_scaled(gathered)
            ixfops.fp8_per_channel_mm(
                quantized, shard, scales, scale, partial, backend="ixmm"
            )
        # Keep MTP target projection on the same BF16 matmul as the local head.
        elif (
            (
                gathered.shape[0] <= 256
                if getattr(self, "use_ixf_linear_for_small_m", False)
                else gathered.shape[0] > 64
            )
            and gathered.is_cuda
            and not self.fp8_mtp
            and gathered.dtype in (torch.float16, torch.bfloat16)
        ):
            ixfops.linear(gathered, shard, output=partial)
        else:
            torch.mm(gathered, shard.t(), out=partial)
        dist.all_to_all_single(received, partial, group=self.group)
        local = received.view(self.group_size, capacity, self.shard_rows)
        # A one-row reshape can alias the exchange buffer across draft steps.
        logits = hidden.new_empty((hidden.shape[0], self.vocab_size))
        logits.view(hidden.shape[0], self.group_size, self.shard_rows).copy_(
            local[:, : hidden.shape[0], :].transpose(0, 1)
        )
        return logits


class DPVocabController:
    """Keep target and draft collective phases aligned with dummy execution."""

    def __init__(
        self,
        projector: DPVocabProjection,
        target_head: Any,
        draft_head: Any,
        *,
        per_request_bound: int = 1,
        dynamic_capacity_supported: bool = False,
    ) -> None:
        if (dynamic_capacity_supported or projector.fp8_mtp) and (
            type(per_request_bound) is not int
            or per_request_bound < 2
            or projector.capacity % per_request_bound
        ):
            raise ValueError("MTP and dynamic capacity require maxseq*(K+1), K>=1")
        self.projector = projector
        self.heads = (target_head,) if draft_head is None else (target_head, draft_head)
        self.expected_projections = (
            1 if draft_head is None else (per_request_bound if projector.fp8_mtp else 2)
        )
        self.pending_target = False
        self.per_request_bound = per_request_bound
        self.dynamic_capacity_supported = dynamic_capacity_supported
        self.dynamic_capacity = False
        self._pair_capacity: int | None = None
        self._pair_projections: int | None = None

    def enable_dynamic_capacity(self) -> None:
        """Enable supported worker RPCs only after profiling and graph capture."""
        self.dynamic_capacity = self.dynamic_capacity_supported

    def capacity_for(self, dp_sync) -> int:
        """Use the all-DP request bound, never a local request/tensor count.

        Unknown or invalid common metadata keeps maximum capacity on all
        participants. A local geometry violation later raises; it must never
        change only that rank's collective size.
        """
        full = self.projector.capacity
        requests = getattr(dp_sync, "num_reqs", None)
        if (
            self.dynamic_capacity
            and type(requests) is int
            and 0 < requests <= full // self.per_request_bound
        ):
            return requests * self.per_request_bound
        return full

    @contextmanager
    def pair(self, dp_sync):
        """Pin one capacity across target, draft and their idle substitutes."""
        if self._pair_capacity is not None or self.pending_target:
            raise RuntimeError("Vocabulary target/draft pairs must not overlap")
        self._pair_capacity = self.capacity_for(dp_sync)
        self._pair_projections = 0
        try:
            yield
            if (
                self._pair_projections != self.expected_projections
                or self.pending_target
            ):
                raise RuntimeError(
                    "Vocabulary pair requires target and draft projections"
                )
        finally:
            self.pending_target = False
            self._pair_capacity = None
            self._pair_projections = None

    def project(self, hidden: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
        capacity = self._pair_capacity or self.projector.capacity
        is_draft = (
            self.projector.fp8_mtp
            and len(self.heads) > 1
            and weight is self.heads[1].weight
        )
        if self._pair_projections is not None:
            if self._pair_projections >= self.expected_projections:
                raise RuntimeError("Unexpected extra vocabulary projection in one pair")
            if self.projector.fp8_mtp and is_draft != (self._pair_projections > 0):
                raise RuntimeError("Expected target followed by MTP draft projections")
            self._pair_projections += 1
        if is_draft:
            # A TP-sharded draft uses different fused GEMV paths for small
            # batches. Preserve the original shard and arithmetic in that case.
            if getattr(self.heads[1], "tp_size", 1) > 1:
                head = self.heads[1]
                return head.quant_method.apply(head, hidden, bias=None)
            # Each autoregressive step samples one row per request.
            return self.projector.project(
                hidden,
                weight,
                capacity=capacity // self.per_request_bound,
                weight_scale=self.heads[1].weight_scale,
            )
        return self.projector.project(hidden, weight, capacity=capacity)

    @contextmanager
    def scope(self):
        token = _active_projection.set(self)
        try:
            yield
        finally:
            _active_projection.reset(token)

    def wrap_sample_tokens(self, runner):
        # Ray's compiled DAG calls the runner directly, bypassing the worker.
        # Own the whole round here, including failures between sample and propose.
        original = runner.sample_tokens

        @wraps(original)
        def sample_tokens(*args, **kwargs):
            if runner.execute_model_state is None:
                return original(*args, **kwargs)
            # The runner clears this state. Keep only the CPU agreement alive.
            with self.pair(runner.execute_model_state.dp_sync):
                return original(*args, **kwargs)

        return sample_tokens

    def wrap_sample(self, original):
        @wraps(original)
        def sample(*args, **kwargs):
            if self.pending_target:
                raise RuntimeError(
                    "Previous target projection has not reached its draft phase"
                )
            # Direct sample/propose calls still need fixed-capacity phase checks.
            if self._pair_capacity is None:
                self._pair_projections = 0
            try:
                with self.scope():
                    result = original(*args, **kwargs)
                if self._pair_projections != 1:
                    raise RuntimeError("Expected exactly one target projection")
                self.pending_target = True
                return result
            finally:
                if not self.pending_target and self._pair_capacity is None:
                    self._pair_projections = None

        return sample

    def wrap_sequential(self, original):
        @wraps(original)
        def sequential(*args, **kwargs):
            with self.scope():
                return original(*args, **kwargs)

        return sequential

    def wrap_propose(self, original):
        # The public proposer accepts positional arguments too. Resolve their
        # positions once at installation, outside the inference loop.
        positional = [
            p.name
            for p in signature(original).parameters.values()
            if p.kind in (Parameter.POSITIONAL_ONLY, Parameter.POSITIONAL_OR_KEYWORD)
        ]
        sync_pos = positional.index("dp_sync") if "dp_sync" in positional else None
        dummy_pos = positional.index("dummy_run") if "dummy_run" in positional else None

        def argument(args, kwargs, name, position, default=None):
            if name in kwargs:
                return kwargs[name]
            return (
                args[position]
                if position is not None and position < len(args)
                else default
            )

        @wraps(original)
        def propose(*args, **kwargs):
            try:
                dp_sync = argument(args, kwargs, "dp_sync", sync_pos)
                dummy_run = argument(args, kwargs, "dummy_run", dummy_pos, False)
                if type(dummy_run) is not bool:
                    raise TypeError("dummy_run must be a host bool")
                if dummy_run and self.pending_target:
                    raise RuntimeError(
                        "Dummy target projection would duplicate an active phase"
                    )
                context = self.pair(dp_sync) if dummy_run else nullcontext()
                with context:
                    if dummy_run:
                        # Idle ranks skip target sampling but must still join its
                        # collective before the common draft phase.
                        self.project(self.projector.dummy, self.heads[0].weight)
                    elif not self.pending_target:
                        raise RuntimeError(
                            "Draft proposal requires a preceding target projection"
                        )
                    if self.dynamic_capacity and (
                        self._pair_capacity is None
                        or self.capacity_for(dp_sync) != self._pair_capacity
                    ):
                        raise RuntimeError(
                            "Target and draft require the same DP capacity agreement"
                        )
                    result = original(*args, **kwargs)
                    if self._pair_projections != self.expected_projections:
                        raise RuntimeError(
                            "Vocabulary pair requires target and draft projections"
                        )
                    return result
            finally:
                # Invalid arguments also abort the round. Propagate the error
                # without retrying or issuing a substitute collective on one rank.
                self.pending_target = False
                if self._pair_capacity is None:
                    self._pair_projections = None

        return propose


def _enable_scoped_head_dispatch() -> None:
    original = LogitsProcessor._apply_head
    if getattr(original, "_ilu_dp_vocab_projection", False):
        return

    @wraps(original)
    def apply_head(processor, lm_head, hidden, bias):
        owner = _active_projection.get()
        if owner is not None and any(lm_head is head for head in owner.heads):
            if bias is not None or processor.head_dtype not in (None, hidden.dtype):
                raise ValueError(
                    "DP vocabulary projection does not change head precision or bias"
                )
            return owner.project(hidden, lm_head.weight)
        return original(processor, lm_head, hidden, bias)

    apply_head._ilu_dp_vocab_projection = True
    LogitsProcessor._apply_head = apply_head


def _projection_inputs(runner, group_size: int) -> tuple[Any, Any, bool, int]:
    """Validate local heads without allocating buffers or creating groups."""
    if hasattr(runner, "_ilu_dp_vocab_projection"):
        raise RuntimeError("DP vocabulary projection is already installed")
    tp_size = get_tp_group().world_size
    if get_pp_group().world_size != 1:
        raise ValueError("DP vocabulary projection requires PP1")
    draft = runner.speculator
    if draft is None:
        raise ValueError("DP vocabulary projection requires a draft speculator")
    language = getattr(runner.model, "language_model", runner.model)
    target_head = language.lm_head
    active_target_head = getattr(
        runner.model,
        "active_lm_head",
        getattr(language, "active_lm_head", target_head),
    )
    if active_target_head is not target_head:
        raise ValueError(
            "DP vocabulary projection is incompatible with quantized or "
            "proxied target LM heads"
        )
    dense_methods = (UnquantizedEmbeddingMethod, UnquantizedLinearMethod)
    if not isinstance(target_head.quant_method, dense_methods):
        raise ValueError("DP vocabulary projection requires a dense target head")
    from vllm.v1.worker.gpu.spec_decode.autoregressive.speculator import (
        AutoRegressiveSpeculator,
    )

    fp8_mtp = False
    if isinstance(draft, AutoRegressiveSpeculator):
        draft_model = getattr(draft, "model", None)
        get_head = getattr(draft_model, "get_dp_vocab_fp8_head", None)
        draft_head = get_head() if get_head is not None else None
        if draft_head is not None:
            if not getattr(
                getattr(draft, "speculative_config", None), "enforce_eager", False
            ):
                raise ValueError("DP vocabulary projection requires an eager draft")
            fp8_mtp = True
            if (
                draft.use_local_argmax_reduction
                or draft.num_speculative_steps < 1
                or target_head.weight.dtype != torch.bfloat16
                or draft_head.tp_size != tp_size
                or getattr(target_head, "tp_size", 1) != tp_size
                or draft_head.weight.shape != target_head.weight.shape
                or draft_head.weight.device != target_head.weight.device
                or draft_head.weight.dtype != torch.float8_e4m3fn
                or group_size < 2
                # Both the TP-local and DP-sharded paths can reach FP8 GEMM.
                or draft_head.weight.ndim != 2
                or draft_head.weight.shape[1] < 64
                or draft_head.weight.shape[1] % 64
                or draft_head.weight.stride(1) != 1
                or draft_head.weight.stride(0) < draft_head.weight.shape[1]
                or not _valid_row_scales(
                    getattr(draft_head, "weight_scale", None),
                    draft_head.weight.shape[0],
                    draft_head.weight.device,
                )
                # Only TP1 slices FP8 weights into additional DP shards.
                or (
                    tp_size == 1
                    and (
                        not draft_head.weight.is_contiguous()
                        or draft_head.weight.shape[0] % (32 * group_size)
                    )
                )
            ):
                raise ValueError(
                    "DP vocabulary projection requires a single FP8 MTP head with aligned shards"
                )
        elif tp_size == 1 and draft.num_speculative_steps >= 1:
            # Target-only projection for TP1 autoregressive drafts without an
            # FP8 DP draft head (e.g., W4A8 or CUDA-graphed MTP drafts).
            draft_head = None
        else:
            raise ValueError(
                "DP vocabulary projection requires a single FP8 MTP head with aligned shards"
            )
    elif (
        tp_size == 1
        and draft.__class__.__name__ == "DSparkSpeculator"
        and draft._draft_topk is None
    ):
        if not draft.speculative_config.enforce_eager:
            raise ValueError("DP vocabulary projection requires an eager draft")
        draft_head = draft.model.lm_head
        if not isinstance(draft_head.quant_method, dense_methods):
            raise ValueError("DP vocabulary projection requires a dense DSpark head")
        if target_head.weight.data_ptr() != draft_head.weight.data_ptr():
            raise ValueError(
                "Target and draft must share the replicated vocabulary weight"
            )
    else:
        raise ValueError("DP vocabulary projection requires DSpark or FP8 MTP")
    if language.logits_processor.head_dtype not in (None, target_head.weight.dtype):
        raise ValueError("DP vocabulary projection preserves the checkpoint head dtype")
    capacity = runner.scheduler_config.max_num_seqs * (draft.num_speculative_steps + 1)
    return target_head, draft_head, fp8_mtp, capacity


def dp_vocab_projection_signature(runner, group_size: int) -> tuple:
    """Describe the collective shape only after all local checks pass."""
    target, draft_head, fp8_mtp, capacity = _projection_inputs(runner, group_size)
    weight = target.weight
    ranks = get_dp_group().ranks
    _validate_projection_geometry(weight, capacity, len(ranks), group_size)
    # Device ordinals and storage addresses are rank-local.
    return (
        tuple(weight.shape),
        weight.dtype,
        fp8_mtp,
        draft_head is not None,
        capacity,
        tuple(ranks),
    )


def install_dp_vocab_projection(runner, group_size: int) -> DPVocabController:
    """Install the opt-in policy after all target and draft weights are loaded.

    Requires PP1. Supports eager DSpark (TP1), eager FP8 MTP (TP1/TP>1; with
    TP-sharded FP8 MTP only the BF16 target projection is distributed across
    DP peers on the same TP lane), and target-only AutoRegressiveSpeculator
    (TP1, e.g. W4A8 or CUDA-graphed MTP drafts).
    Prompt-logprob projections outside the sampler scope retain the original
    implementation. The whole fixed-size subgroup is initialized collectively
    before memory profiling so its buffers are included in the KV budget.
    """
    target_head, draft_head, fp8_mtp, capacity = _projection_inputs(runner, group_size)
    draft = runner.speculator
    owner = DPVocabProjection(
        target_head.weight,
        capacity,
        list(get_dp_group().ranks),
        group_size,
        fp8_mtp=fp8_mtp,
    )
    if draft_head is None and is_ivcore30():
        owner.use_ixf_linear_for_small_m = True
    owner.project(owner.dummy, target_head.weight)
    torch.cuda.synchronize()
    # Ray's compiled DAG can bypass Worker.sample_tokens. Keep one common
    # maximum-capacity policy there and for unknown/custom executors, rather
    # than allowing real and idle ranks to select different buffer extents.
    dynamic_supported = (
        runner.parallel_config.distributed_executor_backend in ("uni", "mp")
        and draft.num_speculative_steps >= 1
        and runner.model_state.num_new_sampled_tokens_per_step == 1
        and owner.shard_rows > 1
    )
    controller = DPVocabController(
        owner,
        target_head,
        draft_head,
        per_request_bound=draft.num_speculative_steps + 1,
        dynamic_capacity_supported=dynamic_supported,
    )
    _enable_scoped_head_dispatch()
    runner.sample_tokens = controller.wrap_sample_tokens(runner)
    runner.sample = controller.wrap_sample(runner.sample)
    if fp8_mtp:
        draft.sample_draft = controller.wrap_sequential(draft.sample_draft)
    elif draft_head is not None:
        draft._sample_sequential = controller.wrap_sequential(draft._sample_sequential)
    draft.propose = controller.wrap_propose(draft.propose)
    runner._ilu_dp_vocab_projection = controller
    logger.info(
        "DP vocabulary projection: group=%d capacity=%d dtype=%s dynamic=%s",
        group_size,
        capacity,
        owner.dtype,
        dynamic_supported,
    )
    return controller
