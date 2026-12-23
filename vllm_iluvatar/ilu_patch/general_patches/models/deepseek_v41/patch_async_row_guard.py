# SPDX-License-Identifier: Apache-2.0
"""Propagate DP8 compact row-guard overflow flags through AsyncOutput.

Corresponds to: vllm/v1/worker/gpu/async_utils.py
Target: AsyncOutput.__init__, AsyncOutput.get_output
Baseline: vLLM 0.31.0 at db9527a468
Why: Compact DP8 prefill bounds expert rows. An overflow must reject the
    distributed output instead of returning incomplete expert results.
How: Copy the row-guard snapshot to the host with the asynchronous output and
    raise when the output is collected and the overflow flag is set.
Scope: AsyncOutput construction when DP8_16K_FIXED_ROW_CAP_PCT is nonzero.
Remove: When the compact expert path checks row capacity before producing output.
"""

from __future__ import annotations

import os

from vllm_iluvatar import envs as ilu_envs
from vllm_iluvatar.ilu_patch import general_patch as p


def register() -> None:
    from vllm_iluvatar.ilu_util import arch

    if not (arch.is_ivcore30() and bool(ilu_envs.VLLM_ILU_DSV41_PERF)):
        return
    if not int(os.environ.get("DP8_16K_FIXED_ROW_CAP_PCT") or "0"):
        return
    p.register_once(__name__, _apply, detail="propagate compact row-guard overflow")


def _apply() -> None:
    import torch
    from vllm.v1.worker.gpu import async_utils

    cls = async_utils.AsyncOutput

    orig_init = cls.__init__
    orig_get_output = cls.get_output

    def _patched_init(self, *args, **kwargs):
        orig_init(self, *args, **kwargs)
        from vllm_iluvatar.models.deepseek_v41.perf.ivcore30.fixed_rows import (
            take_snapshot,
        )

        snapshot = take_snapshot()
        self._row_snapshot = snapshot
        self._row_overflow = None
        if snapshot is not None:
            copy_stream = kwargs.get("copy_stream")
            if copy_stream is None and len(args) >= 5:
                copy_stream = args[4]
            if isinstance(copy_stream, torch.cuda.Stream):
                with torch.cuda.stream(copy_stream):
                    self._row_overflow = snapshot.to("cpu", non_blocking=True)
                    self.copy_event.record(copy_stream)
            else:
                self._row_overflow = snapshot.to("cpu", non_blocking=True)

    def _patched_get_output(self):
        self.copy_event.synchronize()
        if (
            getattr(self, "_row_overflow", None) is not None
            and self._row_overflow.item()
        ):
            raise RuntimeError(
                "16K expert row capacity exceeded; rejecting distributed output"
            )
        return orig_get_output(self)

    cls.__init__ = _patched_init
    cls.get_output = _patched_get_output
