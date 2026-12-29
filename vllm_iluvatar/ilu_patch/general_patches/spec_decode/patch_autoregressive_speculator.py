# SPDX-License-Identifier: Apache-2.0
"""Wiring for the Iluvatar ``AutoRegressiveSpeculator`` Option B override.

Corresponds to: vllm/v1/worker/gpu/spec_decode/autoregressive/speculator.py

ILU general-plugins patch, auto-discovered from the centralized
``ilu_patch.general_patches`` package during ``register_general``.

The override implementation lives in
``vllm_iluvatar.v1.worker.gpu.spec_decode.autoregressive.speculator``; this
module only performs register-time wiring.

Target   : AutoRegressiveSpeculator initialization, capture and draft replay.
Baseline : v0.31.0 (db9527a468)
Why      : capturing ixfd TP logits all_gather in the draft graph can affect
           later target logits. Both the first step and non-fused later steps
           sample after FULL graph replay. The upstream eager fallback still
           performs its own sampling.
How      : substitute graph-safe forward callbacks during capture, then run
           the sampling tails from propose and _multi_step_decode. Honor the
           draft-specific enforce_eager setting independently of the target.
Remove   : when ixfd exposes a graph-safe all_gather (stream-bound or
           buffer-registered) so the collective can stay in the captured graph,
           and when upstream honors speculative_config.enforce_eager in
           AutoRegressiveSpeculator.
"""

from __future__ import annotations

from types import SimpleNamespace

from vllm_iluvatar.ilu_patch import general_patch as p


def register() -> None:
    """Register the Iluvatar AutoRegressiveSpeculator Option B override."""
    p.register_once(
        __name__,
        _apply,
        detail="AutoRegressiveSpeculator Option B (graph-safe draft decode)",
    )


def _apply() -> None:
    from vllm.v1.worker.gpu.spec_decode.autoregressive.speculator import (
        AutoRegressiveSpeculator,
    )
    from vllm.v1.worker.gpu.spec_decode.mtp.speculator import MTPSpeculator

    from vllm_iluvatar.v1.worker.gpu.spec_decode.autoregressive.speculator import (
        _generate_draft_graph_part,
        _generate_draft_tail,
        _prefill_graph_part,
        make_capture,
        make_capture_eager,
        make_init,
        make_init_cudagraph_manager,
        make_multi_step_decode,
        make_on_multi_step_decode_begin,
        make_on_multi_step_decode_end,
        make_on_prefill_begin,
        make_propose,
    )

    orig_init = AutoRegressiveSpeculator.__init__
    orig_capture = AutoRegressiveSpeculator.capture
    orig_msd = AutoRegressiveSpeculator._multi_step_decode
    orig_init_cg = AutoRegressiveSpeculator.init_cudagraph_manager
    orig_prefill_begin = AutoRegressiveSpeculator.on_prefill_begin
    orig_msd_begin = AutoRegressiveSpeculator.on_multi_step_decode_begin
    orig_msd_end = AutoRegressiveSpeculator.on_multi_step_decode_end
    orig_mtp_prefill_begin = MTPSpeculator.on_prefill_begin
    orig_mtp_msd_begin = MTPSpeculator.on_multi_step_decode_begin
    orig_mtp_msd_end = MTPSpeculator.on_multi_step_decode_end

    wrapped_init = make_init(orig_init)
    # Option B capture first, then the eager-draft skip on the outside so the
    # skip wins before any graph-safe routing is set up.
    wrapped_capture = make_capture_eager(make_capture(orig_capture))
    wrapped_propose = make_propose(AutoRegressiveSpeculator.propose)
    wrapped_msd = make_multi_step_decode(orig_msd)
    wrapped_init_cg = make_init_cudagraph_manager(orig_init_cg)
    wrapped_prefill_begin = make_on_prefill_begin(orig_prefill_begin)
    wrapped_msd_begin = make_on_multi_step_decode_begin(orig_msd_begin)
    wrapped_msd_end = make_on_multi_step_decode_end(orig_msd_end)
    wrapped_mtp_prefill_begin = make_on_prefill_begin(orig_mtp_prefill_begin)
    wrapped_mtp_msd_begin = make_on_multi_step_decode_begin(orig_mtp_msd_begin)
    wrapped_mtp_msd_end = make_on_multi_step_decode_end(orig_mtp_msd_end)

    p.check_signatures(
        AutoRegressiveSpeculator,
        SimpleNamespace(
            __init__=wrapped_init,
            capture=wrapped_capture,
            propose=wrapped_propose,
            _multi_step_decode=wrapped_msd,
            init_cudagraph_manager=wrapped_init_cg,
            on_prefill_begin=wrapped_prefill_begin,
            on_multi_step_decode_begin=wrapped_msd_begin,
            on_multi_step_decode_end=wrapped_msd_end,
        ),
        [
            "__init__",
            "capture",
            "propose",
            "_multi_step_decode",
            "init_cudagraph_manager",
            "on_prefill_begin",
            "on_multi_step_decode_begin",
            "on_multi_step_decode_end",
        ],
        strict=True,
    )
    p.check_signatures(
        MTPSpeculator,
        SimpleNamespace(
            on_prefill_begin=wrapped_mtp_prefill_begin,
            on_multi_step_decode_begin=wrapped_mtp_msd_begin,
            on_multi_step_decode_end=wrapped_mtp_msd_end,
        ),
        [
            "on_prefill_begin",
            "on_multi_step_decode_begin",
            "on_multi_step_decode_end",
        ],
        strict=True,
    )

    # [ILU override] __init__ - delta: allocate two persistent graph-output
    # buffers (_cg_out_last_hidden / _cg_out_hidden) for the captured part.
    AutoRegressiveSpeculator.__init__ = wrapped_init
    # [ILU override] capture - delta: non-fused decode_fn routes to
    # _generate_draft_graph_part (graph-safe) instead of _generate_draft, and
    # capture is skipped entirely when the draft runs eagerly.
    AutoRegressiveSpeculator._prefill_graph_part = _prefill_graph_part
    AutoRegressiveSpeculator.propose = wrapped_propose
    AutoRegressiveSpeculator.capture = wrapped_capture
    # [ILU override] _multi_step_decode - delta: each FULL replay is followed
    # by the eager tail _generate_draft_tail (all_gather + argmax + update).
    AutoRegressiveSpeculator._multi_step_decode = wrapped_msd
    # [ILU override] init_cudagraph_manager - delta: honor
    # speculative_config.enforce_eager by forcing CUDAGraphMode.NONE.
    AutoRegressiveSpeculator.init_cudagraph_manager = wrapped_init_cg
    # [ILU override] on_prefill_begin / on_multi_step_decode_{begin,end} -
    # delta: notify draft models implementing set_draft_multi_step_active(bool)
    # when entering/leaving unverified multi-step decode (Steps 1..K-1).
    # MTPSpeculator overrides these three hooks without calling super(), so
    # wrap both classes (set_draft_multi_step_active is idempotent).
    AutoRegressiveSpeculator.on_prefill_begin = wrapped_prefill_begin
    AutoRegressiveSpeculator.on_multi_step_decode_begin = wrapped_msd_begin
    AutoRegressiveSpeculator.on_multi_step_decode_end = wrapped_msd_end
    MTPSpeculator.on_prefill_begin = wrapped_mtp_prefill_begin
    MTPSpeculator.on_multi_step_decode_begin = wrapped_mtp_msd_begin
    MTPSpeculator.on_multi_step_decode_end = wrapped_mtp_msd_end
    AutoRegressiveSpeculator._generate_draft_graph_part = _generate_draft_graph_part
    AutoRegressiveSpeculator._generate_draft_tail = _generate_draft_tail
