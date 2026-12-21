# SPDX-License-Identifier: Apache-2.0
"""Iluvatar ``AutoRegressiveSpeculator`` Option B draft-decode override.

Corresponds to: vllm/v1/worker/gpu/spec_decode/autoregressive/speculator.py ::
``AutoRegressiveSpeculator.__init__`` / ``capture`` / ``_multi_step_decode``

The first draft step and subsequent non-fused decode steps capture the model
forward but sample eagerly after FULL graph replay. Capturing the TP logits
all_gather during draft graph memory profiling can corrupt later target output.
The first step saves the selected LM-head inputs, recurrent state and positions.
Subsequent steps reuse the same LM-head input buffer. Both paths sample only
the live requests, even when the captured batch includes padding.

Option B still alternates a captured graph replay with an eager all_gather
tail on the same ixfd communicator. ``make_init_cudagraph_manager`` /
``make_capture_eager`` add an escape hatch: with
``speculative_config.enforce_eager`` the draft runs without any CUDA graph, so
that alternation disappears while the target keeps its decode graph. The
community ``AutoRegressiveSpeculator`` derives the draft graph mode purely from
the target's and never reads ``enforce_eager``; ``DFlashSpeculator`` already has
the equivalent override.

Baseline : v0.31.0 (db9527a468)
"""

from __future__ import annotations

import functools
from collections.abc import Callable
from typing import Any

import torch
from vllm.config.compilation import CUDAGraphMode
from vllm.logger import init_logger
from vllm.v1.worker.gpu.spec_decode.autoregressive.speculator import (
    update_draft_inputs,
)

from vllm_iluvatar import envs as ilu_envs
from vllm_iluvatar.ilu_util.arch import is_ivcore11, is_ivcore30

logger = init_logger(__name__)

# Module-level arch predicate so CPU unit tests can monkeypatch it.
_is_ivcore30_fn = is_ivcore30


def _use_tp1_full_draft_graph(speculator: Any) -> bool:
    """True when TP=1 on ivcore30 can capture the full draft routine without Option B."""
    vllm_config = getattr(speculator, "vllm_config", None)
    parallel_config = getattr(vllm_config, "parallel_config", None)
    return (
        getattr(parallel_config, "tensor_parallel_size", None) == 1
        and _is_ivcore30_fn()
        and ilu_envs.VLLM_ILU_TP1_FULL_DRAFT_GRAPH
    )


def _uses_in_graph_local_argmax(speculator: Any) -> bool:
    """True when the draft model opts in and uses IluLogitsProcessor's graph-safe all_reduce."""
    if not (
        is_ivcore11()
        and getattr(speculator, "use_local_argmax_reduction", False)
        and getattr(speculator, "draft_logits", None) is None
    ):
        return False
    from vllm_iluvatar.model_executor.layers.logits_processor import (
        IluLogitsProcessor,
    )

    model = getattr(speculator, "model", None)
    candidates = (model, getattr(model, "model", None))
    has_opt_in = any(
        getattr(candidate, "supports_in_graph_local_argmax", False) is True
        for candidate in candidates
    )
    if not has_opt_in:
        return False
    return any(
        isinstance(getattr(candidate, "logits_processor", None), IluLogitsProcessor)
        for candidate in candidates
    )


def make_init(orig_init: Callable[..., None]) -> Callable[..., None]:
    """Wrap ``__init__`` to allocate the two persistent graph-output buffers."""

    @functools.wraps(orig_init)
    def __init__(self, vllm_config, device):  # type: ignore[no-redef]
        orig_init(self, vllm_config, device)
        # Persistent buffers for the captured _run_model outputs. Allocated
        # here (regular pool, before any graph pool) so the address is stable
        # across capture and replay; sized for the decode batch (num_reqs).
        # Sampling consumes the LM head input. The recurrent state below
        # can be wider when the draft carries multiple HC residual streams.
        self._cg_out_last_hidden = torch.zeros(
            self.max_num_reqs,
            self.draft_model_config.get_hidden_size(),
            dtype=self.dtype,
            device=device,
        )
        self._cg_out_hidden = torch.zeros(
            self.max_num_reqs, self.hidden_size, dtype=self.dtype, device=device
        )

    return __init__


def make_load_model(orig_load_model: Callable[..., None]) -> Callable[..., None]:
    """Finalize shared target_lm_head FP8 draft proxies and auto-enable local
    argmax reduction when a TP=1 draft model provides DP-sharded top-token
    selection inside FULL draft CUDA graphs."""

    @functools.wraps(orig_load_model)
    def load_model(self, target_model):  # type: ignore[no-redef]
        orig_load_model(self, target_model)
        vllm_config = getattr(self, "vllm_config", None)
        model_config = getattr(vllm_config, "model_config", None)
        draft_eager = getattr(self.speculative_config, "enforce_eager", False) or (
            getattr(model_config, "enforce_eager", False)
        )
        can_auto_local_argmax = (
            not self.use_local_argmax_reduction
            and not draft_eager
            and _use_tp1_full_draft_graph(self)
            and self.draft_logits is None
            and getattr(self.speculative_config, "draft_sample_method", None)
            != "probabilistic"
            and not self.use_acceptance_estimator
            and self.draft_watermarker is None
        )
        prepare_fn = getattr(self.model, "prepare_fp8_draft_lm_head", None)
        if callable(prepare_fn):
            prepare_fn(allow_dp_shard=can_auto_local_argmax)
        if can_auto_local_argmax and getattr(
            self.model, "supports_dp_sharded_top_tokens", False
        ):
            self.use_local_argmax_reduction = True
            self._validate_local_argmax_reduction()
            logger.info_once(
                "AutoRegressiveSpeculator: enabled DP-sharded draft top-token "
                "reduction (get_top_tokens) for %s",
                type(self.model).__name__,
            )

    return load_model


def make_capture(orig_capture: Callable[..., None]) -> Callable[..., None]:
    """Stage first and later step outputs during capture; keep eager callbacks intact."""

    @functools.wraps(orig_capture)
    def capture(self):  # type: ignore[no-redef]
        # Under TP=1, compute_logits performs no ixfd TP all_gather, so the full
        # _generate_draft / _generate_fused_drafts routine (including sample_draft
        # + update_draft_inputs) is 100% CUDA-graph-safe with zero eager tail.
        fused_multi_step = getattr(self, "use_fused_multi_step_decode", False)
        if _use_tp1_full_draft_graph(self):
            logger.info_once(
                "AutoRegressiveSpeculator: TP=1 full draft CUDA graph active (fused_multi_step=%s)",
                fused_multi_step,
            )
            model = getattr(self, "model", None)
            if model is not None and hasattr(model, "_in_dp_lockstep_capture"):
                model._in_dp_lockstep_capture = True
                try:
                    return orig_capture(self)
                finally:
                    model._in_dp_lockstep_capture = False
            return orig_capture(self)
        if _uses_in_graph_local_argmax(self):
            return orig_capture(self)
        # Option B runs sample_draft + update_draft_inputs eagerly after each
        # per-step decode graph replay (_multi_step_decode). Fused multi-step
        # decode would loop _generate_draft_graph_part inside one graph without
        # sampling or updating draft_tokens[:, 1:]. Disable it for TP>1 Option B.
        if fused_multi_step:
            logger.info_once(
                "AutoRegressiveSpeculator: disabling fused multi-step draft decode under TP>1 Option B"
            )
            self.use_fused_multi_step_decode = False
        # Shadow the instance attribute so community capture's
        # `decode_fn = ... else self._generate_draft` resolves to the
        # graph-safe part.
        self.__dict__["_prefill"] = self._prefill_graph_part
        self.__dict__["_generate_draft"] = self._generate_draft_graph_part
        try:
            orig_capture(self)
        finally:
            # Drop the shadow so self._generate_draft falls back to the real
            # class method (used by the eager fallback path).
            self.__dict__.pop("_prefill", None)
            self.__dict__.pop("_generate_draft", None)

    return capture


def _prefill_graph_part(
    self,
    num_reqs,
    num_tokens,
    attn_metadata,
    slot_mappings,
    num_tokens_across_dp,
    cudagraph_runtime_mode=CUDAGraphMode.NONE,
    mm_inputs=None,
):
    """Stage first-step sampling inputs while preserving upstream prefill state."""
    last = self.last_token_indices[:num_reqs]
    positions = self.input_buffers.positions[last]
    last_hidden, hidden = self._run_model(
        num_tokens,
        attn_metadata,
        slot_mappings,
        num_tokens_across_dp=num_tokens_across_dp,
        cudagraph_runtime_mode=cudagraph_runtime_mode,
        mm_inputs=mm_inputs,
    )
    if self.pcp_manager is not None:
        last_hidden, hidden = self.pcp_manager.restore_draft_prefill(
            last_hidden, hidden
        )

    sample_hidden = last_hidden[last]
    self._cg_out_last_hidden[:num_reqs].copy_(sample_hidden)
    self.hidden_states[:num_reqs].copy_(
        sample_hidden if hidden is last_hidden else hidden[last]
    )
    self.input_buffers.positions[:num_reqs].copy_(positions)
    self.sample_src_positions[:num_reqs].copy_(positions + 1)


def make_propose(orig_propose):
    """Sample the first token after FULL replay, using the live request count."""

    @functools.wraps(orig_propose)
    def propose(self, input_batch, *args, **kwargs):
        if _use_tp1_full_draft_graph(self):
            return orig_propose(self, input_batch, *args, **kwargs)
        mgr = self.prefill_cudagraph_manager
        if (
            mgr is None
            or mgr.cudagraph_mode == CUDAGraphMode.NONE
            or _uses_in_graph_local_argmax(self)
        ):
            return orig_propose(self, input_batch, *args, **kwargs)

        replay = mgr.run_fullgraph

        def replay_and_sample(desc):
            replay(desc)
            n = input_batch.num_reqs
            self.draft_tokens[:n, 0] = self.sample_draft(
                self._cg_out_last_hidden[:n],
                self.sample_src_positions[:n],
                self.idx_mapping[:n],
                self.temperature,
                self.seeds,
                self.current_draft_step,
                self.draft_logits,
            )

        mgr.run_fullgraph = replay_and_sample
        try:
            return orig_propose(self, input_batch, *args, **kwargs)
        finally:
            mgr.run_fullgraph = replay

    return propose


def make_multi_step_decode(
    orig_msd: Callable[..., None],
) -> Callable[..., None]:
    """Wrap ``_multi_step_decode`` so each FULL-graph replay is followed by the
    eager tail (``_generate_draft_tail``), which runs the non-graph-safe
    all_gather + argmax + update.

    Done by temporarily wrapping ``run_fullgraph`` on this speculator's decode
    cudagraph manager for the duration of the community method, so the tail
    interleaves per step without re-implementing the loop.
    """

    @functools.wraps(orig_msd)
    def _multi_step_decode(  # type: ignore[no-redef]
        self,
        num_reqs,
        skip_attn,
        batch_desc,
        num_tokens_across_dp,
        seq_lens_cpu_upper_bound,
    ):
        if _use_tp1_full_draft_graph(self):
            return orig_msd(
                self,
                num_reqs,
                skip_attn,
                batch_desc,
                num_tokens_across_dp,
                seq_lens_cpu_upper_bound,
            )
        mgr = self.decode_cudagraph_manager
        orig_rfg = None if mgr is None else mgr.run_fullgraph

        def run_fullgraph_with_tail(desc):
            assert orig_rfg is not None
            orig_rfg(desc)
            self._generate_draft_tail(num_reqs)

        if (
            mgr is not None
            and batch_desc.cg_mode == CUDAGraphMode.FULL
            and not _uses_in_graph_local_argmax(self)
        ):
            mgr.run_fullgraph = run_fullgraph_with_tail  # type: ignore[method-assign]
        try:
            orig_msd(
                self,
                num_reqs,
                skip_attn,
                batch_desc,
                num_tokens_across_dp,
                seq_lens_cpu_upper_bound,
            )
        finally:
            if mgr is not None and orig_rfg is not None:
                mgr.run_fullgraph = orig_rfg  # type: ignore[method-assign]

    return _multi_step_decode


def _generate_draft_graph_part(
    self,
    num_reqs: int,
    num_tokens_padded: int,
    attn_metadata: dict[str, Any] | None,
    slot_mappings: dict[str, torch.Tensor] | None,
    num_tokens_across_dp: torch.Tensor | None,
    cudagraph_runtime_mode: CUDAGraphMode = CUDAGraphMode.NONE,
) -> None:
    """Graph-captured part of ``_generate_draft``: ``_prepare_eplb_forward`` +
    ``_run_model`` only (collectives here are in-place all_reduce, graph-safe)
    and a copy of the two hidden-state outputs into persistent buffers. The TP
    all_gather (in ``compute_logits``) is deliberately excluded — it is not
    graph-safe on ixfd and runs eager in ``_generate_draft_tail``.
    """
    self._prepare_eplb_forward(num_reqs)
    last_hidden_states, hidden_states = self._run_model(
        num_tokens_padded,
        attn_metadata,
        slot_mappings,
        num_tokens_across_dp,
        cudagraph_runtime_mode,
    )
    # Copy into pre-allocated persistent buffers (NOT graph-pool tensors). The
    # copy is captured, so on replay it writes the replayed _run_model outputs
    # here; the eager tail reads these. No graph-pool tensor is kept past
    # capture (holding those corrupts the shared graph pool's address reuse).
    self._cg_out_last_hidden[:num_reqs].copy_(last_hidden_states[:num_reqs])
    self._cg_out_hidden[:num_reqs].copy_(hidden_states[:num_reqs])


def _generate_draft_tail(self, num_reqs: int) -> None:
    """Eager tail of ``_generate_draft``, run after the decode graph replay.
    Reads the persistent buffers filled by the captured graph and runs
    ``sample_draft`` (TP all_gather + argmax) + ``update_draft_inputs``, which
    are not captured because the all_gather is not graph-safe on ixfd.
    """
    idx_mapping = self.idx_mapping[:num_reqs]
    sample_hidden_states = self._cg_out_last_hidden[:num_reqs]
    sample_src_positions = self.sample_src_positions[:num_reqs]
    draft_tokens = self.sample_draft(
        sample_hidden_states,
        sample_src_positions,
        idx_mapping,
        self.temperature,
        self.seeds,
        self.current_draft_step,
        self.draft_logits,
    )

    update_draft_inputs(
        draft_tokens,
        self.current_draft_step,
        self._cg_out_hidden,
        self.draft_tokens,
        self.hidden_states,
        self.input_buffers,
        self.sample_src_positions,
        num_reqs,
        self.max_model_len,
        self.num_speculative_steps,
        advance_draft_positions=self.advance_draft_positions,
    )


def make_init_cudagraph_manager(
    orig_init_cg: Callable[..., None],
) -> Callable[..., None]:
    """Honor ``speculative_config.enforce_eager`` on autoregressive speculators.

    Community ``init_cudagraph_manager`` derives the draft's graph mode from the
    target's, so a FULL target decode graph forces FULL draft decode graphs with
    no way to separate them. Forcing ``NONE`` here runs the draft eagerly while
    the target keeps its own graphs.
    """

    @functools.wraps(orig_init_cg)
    def init_cudagraph_manager(  # type: ignore[no-redef]
        self, cudagraph_mode: CUDAGraphMode
    ) -> None:
        if getattr(self.speculative_config, "enforce_eager", False):
            logger.info(
                "%s has speculative_config.enforce_eager=True; running the "
                "draft eagerly (no CUDA graph for the draft model).",
                type(self).__name__,
            )
            cudagraph_mode = CUDAGraphMode.NONE
        orig_init_cg(self, cudagraph_mode)

    return init_cudagraph_manager


def make_capture_eager(orig_capture: Callable[..., None]) -> Callable[..., None]:
    """Skip draft CUDA graph capture when the draft runs eagerly.

    Wraps whatever ``capture`` is already installed (including Option B's), so
    the graph-safe routing stays in place for the non-eager path.
    """

    @functools.wraps(orig_capture)
    def capture(self) -> None:  # type: ignore[no-redef]
        mgr = self.prefill_cudagraph_manager
        if mgr is not None and mgr.cudagraph_mode == CUDAGraphMode.NONE:
            logger.info(
                "Skipping CUDA graph capture for %s (eager draft).",
                type(self).__name__,
            )
            return
        orig_capture(self)

    return capture
