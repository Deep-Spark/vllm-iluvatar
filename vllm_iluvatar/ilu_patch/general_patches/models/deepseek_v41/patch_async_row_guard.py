# SPDX-License-Identifier: Apache-2.0
"""Propagate DP8 compact row-guard overflow flags through AsyncOutput."""

from __future__ import annotations

import torch


def register() -> None:
    from vllm.v1.worker.gpu import async_utils

    cls = async_utils.AsyncOutput
    if getattr(cls, "_ilu_row_guard_patched", False):
        return

    orig_init = cls.__init__
    orig_get_output = cls.get_output

    def _patched_init(self, *args, **kwargs):
        orig_init(self, *args, **kwargs)
        from vllm_iluvatar.models.deepseek_v41.fixed_rows import take_snapshot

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
    cls._ilu_row_guard_patched = True
