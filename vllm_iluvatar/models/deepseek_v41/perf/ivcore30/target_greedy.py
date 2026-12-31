# SPDX-License-Identifier: Apache-2.0
"""Rank-local fused Target LM-Head Greedy Argmax + Speculative Verification for CQ."""

from __future__ import annotations

import inspect
from typing import Any

import numpy as np
import torch
from dsv41_kernels.ivcore30 import dspark

_MAX_FAST_TOKENS = 256
_FUSED_MAX_TOKENS = 64


def _device_index(device: torch.device) -> int:
    return device.index if device.index is not None else torch.cuda.current_device()


class _TargetGreedyState:
    def __init__(self) -> None:
        self._workspaces: dict[int, torch.Tensor] = {}
        self._dense_bufs: dict[
            int, tuple[torch.Tensor, torch.Tensor, torch.Tensor]
        ] = {}

    def get_workspace(self, device: torch.device) -> torch.Tensor:
        dev_idx = _device_index(device)
        ws = self._workspaces.get(dev_idx)
        req_bytes = dspark.target_greedy_workspace_bytes(256, 128)
        if ws is None or ws.numel() < req_bytes:
            ws = torch.empty(req_bytes, dtype=torch.uint8, device=device)
            self._workspaces[dev_idx] = ws
        return ws

    def reserve_dense(self, device: torch.device, vocab: int) -> int:
        dev_idx = _device_index(device)
        if dev_idx in self._dense_bufs:
            return 0
        entry = (
            torch.empty((_MAX_FAST_TOKENS, 5120), dtype=torch.bfloat16, device=device),
            torch.empty((_MAX_FAST_TOKENS, vocab), dtype=torch.bfloat16, device=device),
            torch.empty((_MAX_FAST_TOKENS,), dtype=torch.int64, device=device),
        )
        self._dense_bufs[dev_idx] = entry
        return sum(tensor.nbytes for tensor in entry)

    def close(self) -> None:
        self._workspaces.clear()
        self._dense_bufs.clear()


_HANDLE: _TargetGreedyState | None = None


def _op_supports_synthetic_al(op: Any) -> bool:
    if op is None:
        return False
    try:
        sig = inspect.signature(op)
        return (
            "synthetic_conditional_rates" in sig.parameters
            and "seeds" in sig.parameters
        )
    except (TypeError, ValueError, AttributeError):
        return False


def _dspark_supports_synthetic_al(op_name: str | None = None) -> bool:
    if op_name is not None:
        return _op_supports_synthetic_al(getattr(dspark, op_name, None))
    return _op_supports_synthetic_al(
        getattr(dspark, "lm_head_greedy_reject", None)
    ) and _op_supports_synthetic_al(getattr(dspark, "verify_sharded_keys", None))


def get_handle() -> _TargetGreedyState:
    global _HANDLE
    if _HANDLE is None:
        _HANDLE = _TargetGreedyState()
    return _HANDLE


def lm_head_argmax(
    hidden_states: torch.Tensor,
    lm_head_weight: torch.Tensor,
    *,
    rms_norm_weight: torch.Tensor | None = None,
    logits_indices: torch.Tensor | None = None,
    vocab_size: int | None = None,
    rms_eps: float = 1e-6,
    out: torch.Tensor | None = None,
    handle: _TargetGreedyState | None = None,
) -> torch.Tensor:
    handle = handle or get_handle()
    num_tokens = (
        int(logits_indices.shape[0])
        if logits_indices is not None
        else int(hidden_states.shape[0])
    )
    vsize = int(lm_head_weight.shape[0] if vocab_size is None else vocab_size)
    if out is None:
        out = torch.empty((num_tokens,), dtype=torch.int64, device=hidden_states.device)
    ws = handle.get_workspace(hidden_states.device)
    return dspark.lm_head_argmax(
        hidden_states,
        lm_head_weight,
        ws,
        out,
        rms_norm_weight=rms_norm_weight,
        logits_indices=logits_indices,
        vocab_size=vsize,
        rms_eps=float(rms_eps),
        config_id=0,
    )


def lm_head_greedy_reject(
    hidden_states: torch.Tensor,
    lm_head_weight: torch.Tensor,
    cu_num_logits: torch.Tensor,
    *,
    draft_token_ids: torch.Tensor | None = None,
    input_ids: torch.Tensor | None = None,
    positions: torch.Tensor | None = None,
    logits_indices: torch.Tensor | None = None,
    idx_mapping: torch.Tensor | None = None,
    seq_lens: torch.Tensor | None = None,
    prefill_len: torch.Tensor | None = None,
    rms_norm_weight: torch.Tensor | None = None,
    max_spec_steps: int = 5,
    vocab_size: int | None = None,
    rms_eps: float = 1e-6,
    synthetic_conditional_rates: torch.Tensor | None = None,
    seeds: torch.Tensor | None = None,
    handle: _TargetGreedyState | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    handle = handle or get_handle()
    num_reqs = int(cu_num_logits.shape[0] - 1)
    out_stride = int(max_spec_steps + 1)
    vsize = int(lm_head_weight.shape[0] if vocab_size is None else vocab_size)

    device = hidden_states.device
    out_sampled = torch.empty((num_reqs, out_stride), dtype=torch.int64, device=device)
    out_num_sampled = torch.empty((num_reqs,), dtype=torch.int32, device=device)
    out_num_rejected = torch.empty((num_reqs,), dtype=torch.int32, device=device)
    ws = handle.get_workspace(device)
    synth_kwargs = (
        {"synthetic_conditional_rates": synthetic_conditional_rates, "seeds": seeds}
        if synthetic_conditional_rates is not None
        else {}
    )
    dspark.lm_head_greedy_reject(
        hidden_states,
        lm_head_weight,
        cu_num_logits,
        ws,
        out_sampled,
        out_num_sampled,
        out_num_rejected,
        rms_norm_weight=rms_norm_weight,
        logits_indices=logits_indices,
        draft_token_ids=draft_token_ids,
        input_ids=input_ids,
        positions=positions,
        idx_mapping=idx_mapping,
        seq_lens=seq_lens,
        prefill_len=prefill_len,
        max_spec_steps=int(max_spec_steps),
        vocab_size=vsize,
        rms_eps=float(rms_eps),
        config_id=0,
        **synth_kwargs,
    )
    return out_sampled, out_num_sampled, out_num_rejected


def can_use_target_greedy_fastpath(
    runner: Any,
    hidden_states: Any,
    input_batch: Any,
    grammar_output: Any,
) -> bool:
    if not getattr(runner, "is_last_pp_rank", True):
        return False
    if getattr(runner, "batch_sharder", None) is not None or hasattr(
        runner, "_ilu_dp_vocab_projection"
    ):
        return False
    if getattr(getattr(runner, "model_config", None), "is_encoder_decoder", False):
        return False
    if grammar_output is not None or getattr(
        input_batch, "has_structured_output_reqs", False
    ):
        return False
    if not isinstance(hidden_states, torch.Tensor):
        return False
    if (
        not hidden_states.is_cuda
        or hidden_states.ndim != 2
        or hidden_states.shape[1] != 5120
        or hidden_states.dtype != torch.bfloat16
        or not hidden_states.is_contiguous()
        or hidden_states.data_ptr() % 4 != 0
    ):
        return False

    num_reqs = int(getattr(input_batch, "num_reqs", 0))
    logits_indices = getattr(input_batch, "logits_indices", None)
    if (
        logits_indices is None
        or logits_indices.ndim != 1
        or not logits_indices.is_contiguous()
    ):
        return False
    if (
        logits_indices.dtype not in (torch.int64, torch.int32)
        or logits_indices.device != hidden_states.device
    ):
        return False
    num_tokens = int(logits_indices.shape[0])
    if (
        num_reqs <= 0
        or num_reqs > _MAX_FAST_TOKENS
        or num_tokens <= 0
        or num_tokens > _MAX_FAST_TOKENS
    ):
        return False

    model = getattr(runner, "model", None)
    language = getattr(model, "language_model", model)
    lm_head = getattr(language, "lm_head", None)
    lp = getattr(language, "logits_processor", None)
    if lm_head is None or lp is None:
        return False
    if (
        getattr(lm_head, "tp_size", 1) != 1
        or getattr(lm_head, "bias", None) is not None
    ):
        return False
    if (
        type(getattr(lm_head, "quant_method", None)).__name__
        != "UnquantizedEmbeddingMethod"
    ):
        return False
    weight = getattr(lm_head, "weight", None)
    if (
        not isinstance(weight, torch.Tensor)
        or weight.ndim != 2
        or weight.shape[1] != 5120
        or weight.dtype != torch.bfloat16
        or weight.device != hidden_states.device
        or not weight.is_contiguous()
        or weight.data_ptr() % 64 != 0
    ):
        return False
    from vllm.model_executor.layers.logits_processor import LogitsProcessor

    from vllm_iluvatar.model_executor.layers.logits_processor import (
        IluLogitsProcessor,
    )

    if type(lp) not in (LogitsProcessor, IluLogitsProcessor):
        return False
    if (
        getattr(lp, "logits_as_input", False)
        or getattr(lp, "soft_cap", None) is not None
    ):
        return False
    if float(getattr(lp, "scale", 1.0)) <= 0.0:
        return False
    org_vocab_size = int(getattr(lp, "org_vocab_size", weight.shape[0]))
    if (
        org_vocab_size <= 0
        or org_vocab_size > weight.shape[0]
        or (num_tokens > _FUSED_MAX_TOKENS and org_vocab_size != weight.shape[0])
        or (org_vocab_size % 16) != 0
    ):
        return False

    sampler = getattr(runner, "sampler", None)
    if sampler is None:
        return False
    if (
        getattr(sampler, "compute_nans", False)
        or getattr(sampler, "return_sampling_mask", False)
        or getattr(sampler, "trace_replay_state", None) is not None
    ):
        return False

    idx_mapping_np = input_batch.idx_mapping_np
    if bool(np.any(sampler.needs_logits_processing[idx_mapping_np])):
        return False
    if not bool(np.all(sampler.sampling_states.temperature.np[idx_mapping_np] == 0.0)):
        return False
    if sampler.get_logprobs_dims(idx_mapping_np) is not None:
        return False

    use_spec_reject = (
        getattr(input_batch, "num_draft_tokens", 0) > 0
        and getattr(runner, "rejection_sampler", None) is not None
    )
    if not use_spec_reject and num_tokens != num_reqs:
        return False
    if use_spec_reject:
        rs = runner.rejection_sampler
        prefill = runner.req_states.prefill_len.gpu
        metadata = (
            (input_batch.input_ids, torch.int32),
            (input_batch.positions, torch.int64),
            (input_batch.idx_mapping, torch.int32),
            (input_batch.seq_lens, torch.int32),
            (input_batch.cu_num_logits, torch.int32),
            (prefill, torch.int32),
        )
        if any(
            t.ndim != 1
            or t.device != hidden_states.device
            or t.dtype != dtype
            or not t.is_contiguous()
            for t, dtype in metadata
        ):
            return False
        if getattr(rs, "watermark_key", None) is not None:
            return False
        synth_rates = getattr(rs, "synthetic_conditional_rates", None)
        if synth_rates is not None:
            if num_tokens > _MAX_FAST_TOKENS:
                return False
            op_name = (
                "verify_sharded_keys"
                if num_tokens > _FUSED_MAX_TOKENS
                else "lm_head_greedy_reject"
            )
            if not _dspark_supports_synthetic_al(op_name):
                return False
            seeds_gpu = getattr(
                getattr(sampler.sampling_states, "seeds", None), "gpu", None
            )
            if (
                not isinstance(synth_rates, torch.Tensor)
                or synth_rates.ndim != 1
                or synth_rates.dtype != torch.float32
                or synth_rates.device != hidden_states.device
                or not synth_rates.is_contiguous()
                or synth_rates.numel() < int(getattr(rs, "num_speculative_steps", 0))
                or not isinstance(seeds_gpu, torch.Tensor)
                or seeds_gpu.ndim != 1
                or seeds_gpu.dtype != torch.int64
                or seeds_gpu.device != hidden_states.device
                or not seeds_gpu.is_contiguous()
            ):
                return False
        max_spec = int(getattr(rs, "num_speculative_steps", 0))
        if max_spec <= 0 or max_spec > 15:
            return False
        speculator = getattr(runner, "speculator", None)
        if getattr(speculator, "draft_logits", None) is not None:
            return False

    return True


def try_sample_target_greedy(
    runner: Any,
    hidden_states: torch.Tensor,
    input_batch: Any,
    grammar_output: Any = None,
) -> Any | None:
    if not can_use_target_greedy_fastpath(
        runner, hidden_states, input_batch, grammar_output
    ):
        return None

    from vllm.v1.worker.gpu.sample.output import SamplerOutput

    language = getattr(runner.model, "language_model", runner.model)
    weight = language.lm_head.weight
    org_vocab_size = int(
        getattr(language.logits_processor, "org_vocab_size", weight.shape[0])
    )
    logits_indices = input_batch.logits_indices
    num_tokens = int(logits_indices.shape[0])
    use_spec_reject = (
        getattr(input_batch, "num_draft_tokens", 0) > 0
        and getattr(runner, "rejection_sampler", None) is not None
    )

    handle = getattr(runner, "_cq_target_greedy", None)
    if num_tokens > _FUSED_MAX_TOKENS:
        if handle is None:
            return None
        device = hidden_states.device
        entry = handle._dense_bufs.get(_device_index(device))
        if entry is None or entry[1].shape[1] != weight.shape[0]:
            return None
        g_buf, l_buf, k_buf = entry
        dspark.gather_rows_bf16(hidden_states, logits_indices, g_buf, num_tokens)
        q_slice = g_buf[:num_tokens]
        logits_slice = l_buf[:num_tokens]
        try:
            import ixformer.inference.functions as ixfops

            ixfops.linear(q_slice, weight, output=logits_slice)
        except ImportError:
            torch.mm(q_slice, weight.t(), out=logits_slice)
        dspark.row_argmax_bf16_keys(logits_slice, k_buf, num_tokens, org_vocab_size, 0)
        num_reqs = int(input_batch.num_reqs)
        if not use_spec_reject:
            sampled_1d = torch.empty((num_tokens,), dtype=torch.int64, device=device)
            dspark.verify_sharded_keys(
                k_buf, 0, num_tokens, 1, sampled_1d, num_tokens, num_reqs, 1
            )
            prefill_len = runner.req_states.prefill_len.gpu[input_batch.idx_mapping]
            is_chunked_prefilling = input_batch.seq_lens < prefill_len
            num_sampled = (~is_chunked_prefilling).to(torch.int32)
            num_rejected = torch.zeros_like(num_sampled)
            out = SamplerOutput(
                sampled_token_ids=sampled_1d.unsqueeze(-1),
                logprobs_tensors=None,
                num_nans=None,
                num_sampled=num_sampled,
                num_rejected=num_rejected,
            )
            return out, num_sampled, num_rejected

        out_stride = int(runner.rejection_sampler.num_speculative_steps) + 1
        out_sampled = torch.empty(
            (num_reqs, out_stride), dtype=torch.int64, device=device
        )
        out_num_sampled = torch.empty((num_reqs,), dtype=torch.int32, device=device)
        out_num_rejected = torch.empty((num_reqs,), dtype=torch.int32, device=device)
        synth_rates = getattr(
            runner.rejection_sampler, "synthetic_conditional_rates", None
        )
        synth_kwargs = (
            {
                "synthetic_conditional_rates": synth_rates,
                "seeds": runner.sampler.sampling_states.seeds.gpu,
            }
            if synth_rates is not None
            else {}
        )
        dspark.verify_sharded_keys(
            k_buf,
            0,
            num_tokens,
            1,
            out_sampled,
            num_tokens,
            num_reqs,
            out_stride,
            cu_num_logits=input_batch.cu_num_logits,
            input_ids=input_batch.input_ids,
            positions=input_batch.positions,
            logits_indices=logits_indices,
            idx_mapping=input_batch.idx_mapping,
            seq_lens=input_batch.seq_lens,
            prefill_len=runner.req_states.prefill_len.gpu,
            out_num_sampled=out_num_sampled,
            out_num_rejected=out_num_rejected,
            **synth_kwargs,
        )
        if getattr(runner, "adaptive_verification", None) is not None:
            runner.adaptive_verification.update_draft_acceptance(
                input_batch.idx_mapping,
                input_batch.cu_num_logits,
                out_num_sampled,
            )
        out = SamplerOutput(
            sampled_token_ids=out_sampled,
            logprobs_tensors=None,
            num_nans=None,
            num_sampled=out_num_sampled,
            num_rejected=out_num_rejected,
        )
        return out, out_num_sampled, out_num_rejected

    if not use_spec_reject:
        sampled_1d = lm_head_argmax(
            hidden_states,
            weight,
            handle=handle,
            logits_indices=input_batch.logits_indices,
            vocab_size=org_vocab_size,
        )
        prefill_len = runner.req_states.prefill_len.gpu[input_batch.idx_mapping]
        is_chunked_prefilling = input_batch.seq_lens < prefill_len
        num_sampled = (~is_chunked_prefilling).to(torch.int32)
        num_rejected = torch.zeros_like(num_sampled)
        out = SamplerOutput(
            sampled_token_ids=sampled_1d.unsqueeze(-1),
            logprobs_tensors=None,
            num_nans=None,
            num_sampled=num_sampled,
            num_rejected=num_rejected,
        )
        return out, num_sampled, num_rejected

    synth_rates = getattr(runner.rejection_sampler, "synthetic_conditional_rates", None)
    synth_kwargs = (
        {
            "synthetic_conditional_rates": synth_rates,
            "seeds": runner.sampler.sampling_states.seeds.gpu,
        }
        if synth_rates is not None
        else {}
    )
    sampled, num_sampled, num_rejected = lm_head_greedy_reject(
        hidden_states,
        weight,
        input_batch.cu_num_logits,
        handle=handle,
        input_ids=input_batch.input_ids,
        positions=input_batch.positions,
        logits_indices=input_batch.logits_indices,
        idx_mapping=input_batch.idx_mapping,
        seq_lens=input_batch.seq_lens,
        prefill_len=runner.req_states.prefill_len.gpu,
        max_spec_steps=int(runner.rejection_sampler.num_speculative_steps),
        vocab_size=org_vocab_size,
        **synth_kwargs,
    )
    if getattr(runner, "adaptive_verification", None) is not None:
        runner.adaptive_verification.update_draft_acceptance(
            input_batch.idx_mapping,
            input_batch.cu_num_logits,
            num_sampled,
        )
    out = SamplerOutput(
        sampled_token_ids=sampled,
        logprobs_tensors=None,
        num_nans=None,
        num_sampled=num_sampled,
        num_rejected=num_rejected,
    )
    return out, num_sampled, num_rejected
