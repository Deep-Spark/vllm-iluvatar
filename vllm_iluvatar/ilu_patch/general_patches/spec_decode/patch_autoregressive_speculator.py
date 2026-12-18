# SPDX-License-Identifier: Apache-2.0
"""Wiring for the Iluvatar ``AutoRegressiveSpeculator`` Option B override.

Corresponds to: vllm/v1/worker/gpu/spec_decode/autoregressive/speculator.py

ILU general-plugins patch, auto-discovered from the centralized
``ilu_patch.general_patches`` package during ``register_general``.

The override implementation lives in
``vllm_iluvatar.v1.worker.gpu.spec_decode.autoregressive.speculator``; this
module only performs register-time wiring.

Target   : AutoRegressiveSpeculator __init__, load_model, capture, propose,
           _multi_step_decode, and init_cudagraph_manager.
Baseline : v0.31.0 (db9527a468)
Why      : under TP>1, capturing ixfd TP logits all_gather in the draft graph
           can affect later target logits (Option B runs sampling eagerly after
           FULL graph replay). Under TP=1 on ivcore30, no TP logits all_gather
           exists so FULL draft graphs capture end-to-end and can enable
           DP-sharded local argmax reduction via load_model.
How      : substitute graph-safe forward callbacks for TP>1 capture and run
           sampling tails in propose/_multi_step_decode; finalize shared LM head
           proxies and enable local argmax reduction in load_model for TP=1
           FULL draft graphs; honor draft-specific enforce_eager independently.
Scope    : all AutoRegressiveSpeculator instances on Iluvatar.
Remove   : when ixfd exposes a graph-safe TP all_gather (stream-bound or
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

    from vllm_iluvatar.v1.worker.gpu.spec_decode.autoregressive.speculator import (
        _generate_draft_graph_part,
        _generate_draft_tail,
        _prefill_graph_part,
        make_capture,
        make_capture_eager,
        make_init,
        make_init_cudagraph_manager,
        make_load_model,
        make_multi_step_decode,
        make_propose,
    )

    orig_init = AutoRegressiveSpeculator.__init__
    orig_load_model = AutoRegressiveSpeculator.load_model
    orig_capture = AutoRegressiveSpeculator.capture
    orig_msd = AutoRegressiveSpeculator._multi_step_decode
    orig_init_cg = AutoRegressiveSpeculator.init_cudagraph_manager

    wrapped_init = make_init(orig_init)
    wrapped_load_model = make_load_model(orig_load_model)
    # Option B capture first, then the eager-draft skip on the outside so the
    # skip wins before any graph-safe routing is set up.
    wrapped_capture = make_capture_eager(make_capture(orig_capture))
    wrapped_propose = make_propose(AutoRegressiveSpeculator.propose)
    wrapped_msd = make_multi_step_decode(orig_msd)
    wrapped_init_cg = make_init_cudagraph_manager(orig_init_cg)

    p.check_signatures(
        AutoRegressiveSpeculator,
        SimpleNamespace(
            __init__=wrapped_init,
            load_model=wrapped_load_model,
            capture=wrapped_capture,
            propose=wrapped_propose,
            _multi_step_decode=wrapped_msd,
            init_cudagraph_manager=wrapped_init_cg,
        ),
        [
            "__init__",
            "load_model",
            "capture",
            "propose",
            "_multi_step_decode",
            "init_cudagraph_manager",
        ],
        strict=True,
    )

    # [ILU override] __init__ - delta: allocate two persistent graph-output
    # buffers (_cg_out_last_hidden / _cg_out_hidden) for the captured part.
    AutoRegressiveSpeculator.__init__ = wrapped_init
    # [ILU override] load_model - delta: auto-enable local argmax reduction
    # when a TP=1 draft model exposes DP-sharded top-token selection.
    AutoRegressiveSpeculator.load_model = wrapped_load_model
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
    AutoRegressiveSpeculator._generate_draft_graph_part = _generate_draft_graph_part
    AutoRegressiveSpeculator._generate_draft_tail = _generate_draft_tail
