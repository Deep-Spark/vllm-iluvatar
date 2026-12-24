# SPDX-License-Identifier: Apache-2.0
"""Target-only vocabulary sharding for uniform, all-rank greedy verification."""

from functools import wraps

import ixformer.inference.functions as ixfops
import numpy as np
import torch
import torch.distributed as dist
import triton
import triton.language as tl
from vllm.distributed import get_dp_group
from vllm.logger import init_logger
from vllm.v1.worker.gpu.sample.output import SamplerOutput

from vllm_iluvatar.v1.worker.gpu.merged_dp_sync import target_vocab_step as active_step
from vllm_iluvatar.v1.worker.idle_dummy_state import is_idle_dummy_batch

logger = init_logger(__name__)


@triton.jit
def _greedy_key(logits, keys, cols, first_id, TILE: tl.constexpr):
    row = tl.program_id(0)
    i = tl.arange(0, TILE)
    score = tl.load(logits + row * cols + i, i < cols, other=-float("inf")).to(
        tl.float32
    )
    score = tl.where(score == score, score, -float("inf"))
    peak = tl.max(score, 0)
    tok = first_id + tl.min(tl.where((score == peak) & (i < cols), i, 2147483647), 0)
    # BF16 scores are exactly representable in FP32. Canonicalize signed zero;
    # when scores tie the smallest global vocabulary index must win.
    bits = tl.where(peak == 0, 0.0, peak).to(tl.int32, bitcast=True)
    ordered = bits ^ ((bits >> 31) & 0x7FFFFFFF)
    key = (ordered.to(tl.int64) << 32) | (2147483647 - tok).to(tl.int64)
    tl.store(keys + row, key)


@triton.jit
def _verify(
    keys,
    ids,
    positions,
    indices,
    req_map,
    prefills,
    seq_lens,
    out,
    sampled,
    rejected,
    rank_offset,
    all_rows,
    GROUP: tl.constexpr,
    WIDTH: tl.constexpr,
    TILE: tl.constexpr,
):
    req = tl.program_id(0)
    off = tl.arange(0, TILE)
    row = req * WIDTH + off
    winner = tl.full((TILE,), -9223372036854775807, tl.int64)
    for peer in tl.static_range(GROUP):
        key = tl.load(
            keys + peer * all_rows + rank_offset + row,
            off < WIDTH,
            other=-9223372036854775807,
        )
        winner = tl.maximum(winner, key)
    tokens = (2147483647 - (winner & 0x7FFFFFFF)).to(tl.int32)
    next_idx = tl.load(indices + row + 1, off + 1 < WIDTH, other=0)
    draft = tl.load(ids + next_idx, (off + 1 < WIDTH) & (next_idx >= 0), other=-1)
    pos = tl.load(positions + next_idx, (off + 1 < WIDTH) & (next_idx >= 0), other=-1)
    r = tl.load(req_map + req)
    prefill = tl.load(prefills + r, r >= 0, other=0)
    equal = (tokens == draft) & (draft >= 0) & (pos - off - 1 >= prefill)
    first = tl.min(tl.where((off < WIDTH - 1) & ~equal, off, WIDTH - 1), 0)
    count = tl.where((r >= 0) & (tl.load(seq_lens + req) >= prefill), first + 1, 0)
    tl.store(out + row, tl.where(off < count, tokens, -1), off < WIDTH)
    tl.store(sampled + req, count)
    tl.store(rejected + req, tl.where(count == 0, 0, WIDTH - count))


_DSPARK_MAX_LOCAL_TOKENS = 256
_DSPARK_MAX_TOTAL_ROWS = 4096


def _load_cq_dspark():
    from vllm_iluvatar.ilu_util.arch import is_ivcore30

    if not is_ivcore30():
        return None
    try:
        from dsv41_kernels.ivcore30 import dspark
    except (ImportError, OSError, RuntimeError):
        return None
    required = (
        "gather_rows_bf16",
        "lm_head_shard_argmax_keys",
        "row_argmax_bf16_keys",
        "verify_sharded_keys",
    )
    return dspark if all(hasattr(dspark, name) for name in required) else None


class TargetVocab:
    def __init__(
        self,
        runner,
        weight,
        group,
        *,
        all_gather_into=None,
        max_fused_tokens: int | None = None,
    ):
        # Reuse the DP transport initialized by MoE. Direct c10d collectives
        # can lazily allocate a second NCCL communicator during the first sample.
        self.group = group
        self.comm = group.device_communicator
        self._all_gather_into = all_gather_into
        self.size, self.rank = group.world_size, group.rank_in_group
        self.width = runner.rejection_sampler.num_speculative_steps + 1
        self.capacity = runner.vllm_config.scheduler_config.max_num_seqs * self.width
        self.weight = weight
        vocab, hidden = weight.shape
        rows = self.size * self.capacity
        self.cols = vocab // self.size
        self.send = weight.new_zeros((self.capacity, hidden))
        self.gathered = weight.new_empty((rows, hidden))
        self.logits = weight.new_empty((rows, self.cols))
        self.keys = weight.new_empty((rows,), dtype=torch.int64)
        self.all_keys = self.keys.new_empty((rows * self.size,))
        self._dspark = self._init_dspark()
        cpu_group = getattr(group, "cpu_group", None)
        if (
            self.size > 1
            and isinstance(cpu_group, dist.ProcessGroup)
            and dist.is_initialized()
        ):
            agree = torch.tensor([int(self._dspark is not None)], dtype=torch.int32)
            dist.all_reduce(agree, op=dist.ReduceOp.MIN, group=cpu_group)
            if not agree.item():
                self._dspark = None
        self.fused_limit = 0
        self.partial = None
        if self._dspark is not None:
            from .perf.ivcore30.target_greedy import _FUSED_MAX_TOKENS

            # Keep the default _FUSED_MAX_TOKENS cap unless the specialized
            # CQ path opts into the full tiled FP32 range (<= 32768 cols).
            limit = (
                min(max_fused_tokens, _DSPARK_MAX_LOCAL_TOKENS)
                if max_fused_tokens is not None and self.cols <= 32768
                else _FUSED_MAX_TOKENS
            )
            self.fused_limit = min(self.capacity, limit)
            self.partial = self.keys.new_empty((self.fused_limit * self.size, 64))
        self.vote = self.capacity_now = 0
        self.hit = False
        self.idle_hit = False

    def _init_dspark(self):
        weight = self.weight
        if (
            not weight.is_cuda
            or weight.dtype != torch.bfloat16
            or not weight.is_contiguous()
            or weight.shape[1] != 5120
            or weight.data_ptr() % 64 != 0
            or self.cols <= 0
            or (self.cols & 1) != 0
            or (self.cols * weight.shape[1] * 2) % 64 != 0
            or not 1 <= self.width <= 16
            or self.gathered.data_ptr() % 64 != 0
        ):
            return None
        return _load_cq_dspark()

    def can_use_dspark(self, cap: int, rows: int) -> bool:
        return (
            self._dspark is not None
            and 0 < cap <= _DSPARK_MAX_LOCAL_TOKENS
            and 0 < rows <= _DSPARK_MAX_TOTAL_ROWS
        )

    def local_vote(self, runner, output, batch):
        if (
            batch is None
            or batch.has_prefill
            or output.has_structured_output_requests
            or batch.num_tokens <= 0
            or batch.num_tokens > self.capacity
            or batch.num_draft_tokens_np is None
            or not np.all(batch.num_draft_tokens_np == self.width - 1)
            or not np.all(batch.num_scheduled_tokens == self.width)
        ):
            return 0
        sampler, idx = runner.sampler, batch.idx_mapping_np
        if (
            np.any(sampler.needs_logits_processing[idx])
            or sampler.get_logprobs_dims(idx) is not None
            or not np.all(sampler.sampling_states.temperature.np[idx] == 0)
        ):
            return 0
        return int(batch.num_tokens)

    def sync_vote(self, *, idle: bool) -> int:
        # An idle participant contributes no rows. Zero still vetoes sharding
        # for an unsupported batch or a rank without the projection hook.
        if idle:
            return -1 if self.fused_limit else 0
        return self.vote

    def resolve_capacity(self, votes: torch.Tensor | None) -> None:
        cap = 0
        if votes is not None and bool(torch.all(votes != 0)):
            cap = max(0, int(votes.max()))
            # Mixed local FP32 and BF16 projections must retain their own precision.
            if 0 < self.fused_limit < cap and bool(
                torch.any((votes > 0) & (votes <= self.fused_limit))
            ):
                cap = 0
        self.capacity_now = cap
        self.vote = 0

    def can_use_batch(
        self, runner, hidden, batch, cap: int, *, use_dspark: bool
    ) -> bool:
        if (
            not isinstance(hidden, torch.Tensor)
            or not hidden.is_cuda
            or hidden.device != self.weight.device
            or hidden.ndim != 2
            or hidden.shape[1] != self.weight.shape[1]
            or hidden.dtype != self.weight.dtype
            or batch is None
            or getattr(batch, "has_prefill", False)
            or batch.num_reqs <= 0
            or not isinstance(batch.logits_indices, torch.Tensor)
            or batch.logits_indices.device != hidden.device
            or batch.logits_indices.numel() != batch.num_reqs * self.width
            or batch.logits_indices.numel() > cap
        ):
            return False
        if not use_dspark:
            return True
        prefill_len = getattr(getattr(runner, "req_states", None), "prefill_len", None)
        prefill_gpu = getattr(prefill_len, "gpu", None)
        cu_num_logits = getattr(batch, "cu_num_logits", None)
        if (
            not hidden.is_contiguous()
            or hidden.data_ptr() % 4 != 0
            or batch.num_reqs > _DSPARK_MAX_LOCAL_TOKENS
            or batch.logits_indices.numel() > _DSPARK_MAX_LOCAL_TOKENS
            or not batch.logits_indices.is_cuda
            or not batch.logits_indices.is_contiguous()
            or batch.logits_indices.dtype not in (torch.int32, torch.int64)
            or cu_num_logits is None
            or prefill_gpu is None
        ):
            return False
        required = (
            (cu_num_logits, torch.int32, batch.num_reqs + 1),
            (batch.input_ids, torch.int32, batch.logits_indices.numel()),
            (batch.positions, torch.int64, batch.logits_indices.numel()),
            (batch.idx_mapping, torch.int32, batch.num_reqs),
            (batch.seq_lens, torch.int32, batch.num_reqs),
            (prefill_gpu, torch.int32, 1),
        )
        return all(
            isinstance(t, torch.Tensor)
            and t.ndim == 1
            and t.is_cuda
            and t.device == hidden.device
            and t.dtype == dtype
            and t.is_contiguous()
            and t.numel() >= min_len
            for t, dtype, min_len in required
        )

    def project(
        self,
        cap: int,
        hidden: torch.Tensor | None = None,
        batch=None,
        *,
        use_dspark: bool = False,
    ) -> tuple[torch.Tensor, int]:
        rows = self.size * cap
        send = self.send[:cap]
        n = 0 if batch is None else int(batch.logits_indices.numel())
        if n < cap:
            send[n:].zero_()
        if n:
            if use_dspark:
                self._dspark.gather_rows_bf16(hidden, batch.logits_indices, send, n)
            else:
                torch.index_select(hidden, 0, batch.logits_indices, out=send[:n])
        gathered = self.gathered[:rows]
        gather_into = self._all_gather_into or self.comm.all_gather_into_tensor
        gather_into(gathered, send)
        first = self.rank * self.cols
        shard = self.weight.narrow(0, first, self.cols)
        keys = self.keys[:rows]
        all_keys = self.all_keys[: rows * self.size]
        if use_dspark:
            if cap <= self.fused_limit:
                self._dspark.lm_head_shard_argmax_keys(
                    gathered,
                    shard,
                    self.partial[:rows],
                    keys,
                    rows,
                    self.cols,
                    first,
                    64,
                )
            else:
                logits = self.logits[:rows]
                ixfops.linear(gathered, shard, output=logits)
                self._dspark.row_argmax_bf16_keys(logits, keys, rows, self.cols, first)
        else:
            ixfops.linear(gathered, shard, output=self.logits[:rows])
            _greedy_key[(rows,)](
                self.logits,
                self.keys,
                self.cols,
                first,
                TILE=triton.next_power_of_2(self.cols),
            )
        # IX transport uses 32-bit element packing; preserve both words of each int64 key
        # identically on both cq_dspark and Triton fallback paths.
        gather_into(all_keys.view(torch.int32), keys.view(torch.int32))
        return all_keys, rows

    def verify(
        self,
        runner,
        batch,
        all_keys: torch.Tensor,
        cap: int,
        rows: int,
        *,
        use_dspark: bool = False,
    ):
        n = batch.num_reqs
        num_tokens = n * self.width
        out = self.keys.new_empty((n, self.width))
        sampled = batch.idx_mapping.new_empty((n,), dtype=torch.int32)
        rejected = torch.empty_like(sampled)
        if use_dspark:
            # Note: local_vote rejects has_prefill batches and downstream slices by
            # out_num_sampled, so chunked-prefill unused tail slots are never read.
            self._dspark.verify_sharded_keys(
                all_keys,
                self.rank * cap,
                rows,
                self.size,
                out,
                num_tokens,
                n,
                self.width,
                cu_num_logits=batch.cu_num_logits,
                input_ids=batch.input_ids,
                positions=batch.positions,
                logits_indices=batch.logits_indices,
                idx_mapping=batch.idx_mapping,
                seq_lens=batch.seq_lens,
                prefill_len=runner.req_states.prefill_len.gpu,
                out_num_sampled=sampled,
                out_num_rejected=rejected,
            )
        else:
            _verify[(n,)](
                all_keys,
                batch.input_ids,
                batch.positions,
                batch.logits_indices,
                batch.idx_mapping,
                runner.req_states.prefill_len.gpu,
                batch.seq_lens,
                out,
                sampled,
                rejected,
                self.rank * cap,
                rows,
                self.size,
                self.width,
                triton.next_power_of_2(self.width),
            )
        if not self.hit:
            self.hit = True
            logger.info(
                "Native target vocabulary sharding executed rank=%d/%d rows=%d backend=%s",
                self.rank,
                self.size,
                rows,
                "cq_dspark" if use_dspark else "triton",
            )
        return SamplerOutput(out, None, None, sampled, rejected), sampled, rejected

    def sample(self, runner, hidden, batch, cap):
        n = batch.num_reqs
        rows = self.size * cap
        assert batch.logits_indices.numel() == n * self.width <= cap
        # Collective backend selection must be strictly cross-rank symmetric (never rank-local).
        use_dspark = self.can_use_dspark(cap, rows)
        if use_dspark and not self.can_use_batch(
            runner, hidden, batch, cap, use_dspark=True
        ):
            raise RuntimeError(
                "Incompatible local batch layout for symmetric cq_dspark target sampling"
            )
        all_keys, rows = self.project(cap, hidden, batch, use_dspark=use_dspark)
        return self.verify(runner, batch, all_keys, cap, rows, use_dspark=use_dspark)


def _supports_target_logits(processor) -> bool:
    from vllm.model_executor.layers.logits_processor import LogitsProcessor

    from vllm_iluvatar.model_executor.layers.logits_processor import IluLogitsProcessor

    # Sharded verification bypasses the processor's projection and transforms.
    return (
        type(processor) in (LogitsProcessor, IluLogitsProcessor)
        and not processor.logits_as_input
        and processor.scale == 1.0
        and processor.head_dtype in (None, torch.bfloat16)
        and processor.soft_cap is None
    )


def install_target_vocab(
    runner,
    *,
    all_gather_factory=None,
    max_fused_tokens: int | None = None,
):
    from vllm.model_executor.layers.vocab_parallel_embedding import (
        ParallelLMHead,
        UnquantizedEmbeddingMethod,
    )
    from vllm.v1.worker.gpu.sample.sampler import Sampler
    from vllm.v1.worker.gpu.spec_decode.rejection_sampler import RejectionSampler

    from vllm_iluvatar import envs as ilu_envs

    if not ilu_envs.VLLM_ILU_MERGE_DP_SYNC:
        return

    cfg = runner.vllm_config.parallel_config
    language = getattr(runner.model, "language_model", runner.model)
    head = getattr(language, "lm_head", None)
    lp = getattr(language, "logits_processor", None)
    rs = runner.rejection_sampler
    if (
        cfg.data_parallel_size not in (8, 16)
        or cfg.pipeline_parallel_size != 1
        or cfg.tensor_parallel_size != 1
        or cfg.decode_context_parallel_size != 1
        or cfg.prefill_context_parallel_size != 1
        or getattr(cfg, "enable_dbo", False)
        or getattr(runner, "ubatch_runner", None) is not None
        or getattr(runner, "pcp_manager", None) is not None
        or runner.batch_sharder is not None
        or runner.adaptive_verification is not None
        or type(runner.sampler) is not Sampler
        or type(rs) is not RejectionSampler
        or rs.use_block_verification
        or getattr(rs, "watermark_key", None) is not None
        or getattr(rs, "synthetic_conditional_rates", None) is not None
        or getattr(runner.speculator, "draft_logits", None) is not None
        or getattr(runner.sampler, "compute_nans", False)
        or getattr(runner.sampler, "return_sampling_mask", False)
        or getattr(runner.sampler, "trace_replay_state", None) is not None
        or not _supports_target_logits(lp)
        or runner.vllm_config.lora_config is not None
        or type(head) is not ParallelLMHead
        or getattr(head, "bias", None) is not None
        or type(head.quant_method) is not UnquantizedEmbeddingMethod
        or head.weight.dtype != torch.bfloat16
        or not head.weight.is_contiguous()
        or head.weight.shape[0] != lp.org_vocab_size
        or lp.org_vocab_size % cfg.data_parallel_size
    ):
        return
    group = get_dp_group()
    if not callable(getattr(group.device_communicator, "all_gather_into_tensor", None)):
        return
    all_gather_into = (
        all_gather_factory(runner, group) if all_gather_factory is not None else None
    )
    state = TargetVocab(
        runner,
        head.weight,
        group,
        all_gather_into=all_gather_into,
        max_fused_tokens=max_fused_tokens,
    )
    gather, execute, sample = (
        runner.gather_batch_req_state,
        runner.execute_model,
        runner.sample,
    )

    @wraps(gather)
    def gather_step(scheduler_output, dummy_run):
        result = gather(scheduler_output, dummy_run)
        state.vote = (
            state.local_vote(runner, scheduler_output, result[0])
            if not dummy_run
            else 0
        )
        return result

    @wraps(execute)
    def execute_step(*args, **kwargs):
        state.vote = state.capacity_now = 0
        token = active_step.set(state)
        try:
            result = execute(*args, **kwargs)
            # Runtime idle ranks skip sample(), but still own a vocab shard.
            if state.capacity_now and is_idle_dummy_batch():
                cap, state.capacity_now = state.capacity_now, 0
                with torch.inference_mode():
                    state.project(
                        cap, use_dspark=state.can_use_dspark(cap, cap * state.size)
                    )
                if not state.idle_hit:
                    state.idle_hit = True
                    logger.info(
                        "Idle target vocabulary shard active rank=%d", state.rank
                    )
            return result
        except BaseException:
            state.capacity_now = 0
            state.vote = 0
            raise
        finally:
            active_step.reset(token)

    @wraps(sample)
    def sample_step(hidden_states, input_batch, grammar_output):
        cap = state.capacity_now
        state.capacity_now = 0
        if cap:
            assert grammar_output is None
            return state.sample(runner, hidden_states, input_batch, cap)
        return sample(hidden_states, input_batch, grammar_output)

    runner.gather_batch_req_state = gather_step
    runner.execute_model = execute_step
    runner.sample = sample_step
    logger.info(
        "Native target vocabulary sharding initialized with Draft graph unchanged"
    )
