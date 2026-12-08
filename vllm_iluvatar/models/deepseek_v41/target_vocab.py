# SPDX-License-Identifier: Apache-2.0
"""Target-only vocabulary sharding for uniform, all-rank greedy verification."""

from functools import wraps

import ixformer.inference.functions as ixfops
import numpy as np
import torch
import triton
import triton.language as tl
from vllm.distributed import get_dp_group
from vllm.logger import init_logger
from vllm.v1.worker.gpu.sample.output import SamplerOutput

from vllm_iluvatar.v1.worker.gpu.merged_dp_sync import target_vocab_step as active_step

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


class TargetVocab:
    def __init__(self, runner, weight, group):
        # Reuse the DP transport initialized by MoE. Direct c10d collectives
        # can lazily allocate a second NCCL communicator during the first sample.
        self.comm = group.device_communicator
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
        self.vote = self.capacity_now = 0
        self.hit = False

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
        return batch.num_tokens

    def sample(self, runner, hidden, batch, cap):
        n = batch.num_reqs
        rows = self.size * cap
        assert batch.logits_indices.numel() == n * self.width <= cap
        torch.index_select(
            hidden, 0, batch.logits_indices, out=self.send[: n * self.width]
        )
        self.comm.all_gather_into_tensor(self.gathered[:rows], self.send[:cap])
        shard = self.weight.narrow(0, self.rank * self.cols, self.cols)
        ixfops.linear(self.gathered[:rows], shard, output=self.logits[:rows])
        _greedy_key[(rows,)](
            self.logits,
            self.keys,
            self.cols,
            self.rank * self.cols,
            TILE=triton.next_power_of_2(self.cols),
        )
        self.comm.all_gather_into_tensor(
            self.all_keys[: rows * self.size], self.keys[:rows]
        )
        out = self.keys.new_empty((n, self.width))
        sampled = batch.idx_mapping.new_empty((n,), dtype=torch.int32)
        rejected = torch.empty_like(sampled)
        _verify[(n,)](
            self.all_keys,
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
                "Native target vocabulary sharding executed rank=%d/%d rows=%d",
                self.rank,
                self.size,
                rows,
            )
        return SamplerOutput(out, None, None, sampled, rejected), sampled, rejected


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


def install_target_vocab(runner):
    from vllm.model_executor.layers.vocab_parallel_embedding import (
        ParallelLMHead,
        UnquantizedEmbeddingMethod,
    )
    from vllm.v1.worker.gpu.sample.sampler import Sampler
    from vllm.v1.worker.gpu.spec_decode.rejection_sampler import RejectionSampler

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
    state = TargetVocab(runner, head.weight, group)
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
            return execute(*args, **kwargs)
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
