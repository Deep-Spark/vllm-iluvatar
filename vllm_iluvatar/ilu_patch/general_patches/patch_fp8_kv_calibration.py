# SPDX-License-Identifier: Apache-2.0
"""Keep the first real FP8 KV write eager on the V1 runner.

Corresponds to: vllm/v1/worker/gpu_model_runner.py
Baseline : v0.31.0 (db9527a468)
Why      : ``_is_uniform_decode`` only compares the batch shape against
           ``uniform_decode_query_len``, so a brand-new prompt of exactly
           that length is decode-graph eligible. Under FULL_DECODE_ONLY it
           can replay a captured graph and write KV at the initial
           scale=1.0, because replay never re-enters the Python calibration
           path. A later eager batch then freezes amax/448 and the earlier
           rows are dequantized with a scale they were not written with.
How      : OR the pending-calibration vote into ``force_eager`` and clear
           microbatching. V1 folds ``force_eager`` into its local dispatch
           before ``coordinate_batch_across_dp``, so the decision rides the
           existing DP all-reduce and costs no extra collective.
Scope    : V1 GPUModelRunner, and only while some layer is unfrozen.
Remove   : when upstream dispatch can defer the first KV write itself.
"""

from __future__ import annotations

import functools
from types import SimpleNamespace

from vllm_iluvatar.ilu_patch import general_patch as p


def register() -> None:
    p.register_once(
        __name__,
        _apply,
        detail="FP8 KV calibration eager gate",
    )


def _apply() -> None:
    from vllm.v1.worker.gpu_model_runner import GPUModelRunner

    _patch_v1_dispatch(GPUModelRunner)


def _patch_v1_dispatch(runner_cls: type) -> None:
    orig = runner_cls._determine_batch_execution_and_padding

    @functools.wraps(orig)
    def _determine_batch_execution_and_padding(
        self,
        num_tokens,
        num_reqs,
        num_scheduled_tokens_np,
        max_num_scheduled_tokens,
        use_cascade_attn,
        allow_microbatching=True,
        force_eager=False,
        force_uniform_decode=None,
        force_has_lora=None,
        force_num_active_loras=None,
        num_encoder_reqs=0,
    ):
        from vllm_iluvatar.v1.worker.fp8_kv_calibration import calibration_pending

        # force_uniform_decode is only set by graph capture, which the worker
        # runs before arming the gate and which must stay capturable.
        if force_uniform_decode is None and calibration_pending():
            force_eager = True
            allow_microbatching = False
        return orig(
            self,
            num_tokens,
            num_reqs,
            num_scheduled_tokens_np,
            max_num_scheduled_tokens,
            use_cascade_attn,
            allow_microbatching=allow_microbatching,
            force_eager=force_eager,
            force_uniform_decode=force_uniform_decode,
            force_has_lora=force_has_lora,
            force_num_active_loras=force_num_active_loras,
            num_encoder_reqs=num_encoder_reqs,
        )

    p.check_signatures(
        runner_cls,
        SimpleNamespace(
            _determine_batch_execution_and_padding=_determine_batch_execution_and_padding
        ),
        ["_determine_batch_execution_and_padding"],
        strict=True,
    )
    runner_cls._determine_batch_execution_and_padding = (
        _determine_batch_execution_and_padding
    )
